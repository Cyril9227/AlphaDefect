"""Policy/value network that scores candidates.

Record embedding = vocab ID embedding + extra ID embedding + kind and zone embeddings + linear map of numeric features.
Power embeddings are added to their creature; monster move intents (current and next few moves) are added to their monster via a small MLP with a zero-initialized last layer; pooling slots (draw, discard, exhaust piles, deck, owned relics) are averaged and join attention as 5 extra records.
Candidate score = MLP([repr of A, repr of B, action kind embedding, candidate vocab embedding, candidate numerics, global repr]).
The value network also reads a privileged pooling of the "draw-pile top" (weighted by true order), invisible to the policy.
The deck-scoring head (deck_score) reads the same encoder's global repr over a "state view" (features.deck_view) and predicts how this deck fares against the act Boss.
Out-of-combat decisions in full runs (route, card pick, event, shop, rest site; see features' macro) use separate candidate and value heads, sharing the encoder with combat:
the two decision types differ in return scale and time horizon and interfere when sharing a head. Old checkpoints lack these heads; they are copied from the combat heads on load, leaving outputs unchanged.
Width and depth are configurable for scale-up comparisons on rented machines; new inputs are added as zero-padded extensions so old checkpoints' outputs are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import features as _features
from .content import content_table, legacy_content_names, remap_columns
from sts2env.protocol import ActionKind, TokenKind, Zone

from .features import N_POOLS


@dataclass
class ModelConfig:
    vocab_size: int = 4096          # headroom so new content IDs don't require reshaping the network
    d: int = 128
    layers: int = 2
    heads: int = 4
    ff_mult: int = 2
    n_kinds: int = 16
    n_zones: int = 16
    n_actions: int = 32
    n_decisions: int = 16
    n_modes: int = 4                # game mode: 0 combat curriculum, 1 full run
    # Append enchantment effect columns to content priors (content.enchant_effects, decision record 180); False = original table. Old checkpoints load as usual when on (new columns zero)
    content_enchant: bool = False
    # Also append card-upgrade delta columns to content priors (decision record 264: cost, keyword and numeric variable changes); placed last with a zero-init map, so outputs are unchanged when enabled
    content_upgrade: bool = False
    # Format 16 info (decision records 204, 205): effective draw, card types shown in event options and relics traded back, pre-rest healing, membership discount prices,
    # each through a zero-init map; when False these layers are not built and the network is identical to before
    obs_v16: bool = False
    # Format 17 info (decision record 209): shop removal count and next price, power order, return-to-hand eligibility,
    # through zero-init maps and gates; not built when False
    obs_v17: bool = False
    # Format 18 info (decision record 210): unclaimed card rewards, next-turn draw, real ? room odds, reroll pool,
    # through zero-init maps and gates; embedding rows for reward-group zones 13-15 are zeroed at launch (train.py). Revealed reward cards are new records, so reward and card-select outputs are not guaranteed unchanged at launch
    obs_v18: bool = False
    # Format 19 info (decision record 227): per-candidate immediate block, frost passive change, expected HP loss and HP left if ending turn after this step (cand_v19),
    # hand cards retained to next turn and cards actually entering hand next turn (v19_lin), unaffordable shop items (power-kind records on the global record, times shop_gate),
    # and the whole event's DynamicVars on event options (option record 8-11, 16-19, feat_v19).
    # All zero-initialized, outputs unchanged at launch; when off, unaffordable-item records are ignored (an old model reads format-19 frames like format-18 frames)
    obs_v19: bool = False
    # Format 26 (Fool v3): candidate features 12, 13 (energy gained now, cards entering hand after), via zero-init cand_v26; outputs unchanged at launch
    obs_v26: bool = False
    # Format 27 (Fool v4): hand record features 20, 21 (game's gold / red glow), via zero-init feat_v27; outputs unchanged at launch.
    # When off these columns feed no projection (an old model reads format-27 frames like format-26 frames)
    obs_v27: bool = False
    # Pre-generated run content (decision record 259): the value head also sees encounters, Bosses, events and Ancients rolled at game start (record kind 17, privileged, training collection only),
    # as action-independent exogenous input reducing out-of-combat advantage noise; invisible to the policy. When on, actor resets request future_content; new layers zero-init, value outputs unchanged at launch
    future_content: bool = False
    # Categorical value head (HL-Gauss, Farebrother et al. 2024; decision record 261): an extra binned output on the value head, returns in [hl_min, hl_max] split into hl_bins bins,
    # trained with cross-entropy on Gaussian-smoothed soft labels; value = expectation over bin centres. The live value is still the scalar head; as hl_beta (buffer, set by the learner per version)
    # rises from 0 to 1 it gradually switches to the categorical expectation; with hl_beta 0 the value output is bit-identical to having no such head
    value_hl: bool = False
    hl_bins: int = 128
    hl_min: float = -2.5
    hl_max: float = 8.0
    # Categorical head reads the trunk only (decision record 261 addendum 2): its input is detached, so cross-entropy trains only the head, not the encoder; the trunk is still trained by the scalar head's MSE
    # (the scalar head's weight in train.py does not drop with hl_beta). Without this, cross-entropy took 46% of trunk gradients and squeezed the scalar head to a third
    hl_detach: bool = False
    # Short-horizon combat auxiliary heads (decision record 261): a small network off the value head input predicts this fight's outcome (logit) and HP still to lose until fight end (fraction of max HP),
    # trained only as an auxiliary loss for shared representations; never enters advantages or changes policy/value outputs
    combat_aux: bool = False
    # Extended out-of-combat attention (decision record 262): in out-of-combat frames the deck, owned relics, act encounter pool, unaffordable shop items and synthesized act-Boss records also enter attention as core records
    # (features.collate_ragged's attend). Kinds 16 (encounter pool) and 18 (Boss record) exceed kind_emb's 16 rows and use a small extra table kind_x.
    # Extra records dilute existing attention weights, so outputs necessarily change when enabled (unlike zero-init additions)
    macro_attend: bool = False
    # Oracle records (decision record 280, value head only): computed upcoming card rewards, potions, elite relics, relic bag, ? room outcomes (engine kind 20).
    # When on, actor resets request oracle; new layers' output maps zero-init, value outputs unchanged at launch
    oracle: bool = False
    # Candidate-conditioned future readout head (2026-11-16, Fool decision record 25; the no-rollout variant of the preferred plan in section 6 of reports/2026-11-15_未来推演上下文与低算力规划):
    # the combat candidate head input z = [candidate refs A, B, action embedding, global g] also feeds a small network fh_pred predicting readouts fh_h steps after taking the candidate
    # (fh_dims dims: value change, HP change, enemy HP fraction change, won within, lost within; labels in actor.future_labels, only the actually chosen step);
    # the readout (detached) goes through small network fh_res as a residual on candidate scores, with fh_res's last layer zero-init so policy outputs are unchanged at launch. Combat candidates only (out-of-combat head untouched)
    future_head: bool = False
    fh_dims: int = 5
    # One recycling pass (AlphaFold-style; 2026-11-20, Ironclad decision record 26): a first pass without gradients;
    # its candidate logits, probs and per-step distribution stats (entropy, max prob, top-2 gap, candidate count) are added through zero-init linear layers to
    # candidate-referenced records (cand_a, cand_b) and the pooling slots, then the whole encoder runs again; candidate action embeddings get an extra term too. Policy, value and other outputs come from the second pass.
    # Value is not recycled: the value head consumes privileged features (draw order, pre-rolled encounters, etc.), and recycling them into the policy would leak future randomness (decision records 161, 214).
    # Old checkpoints load as usual when on (rcy_ layers are 0, model._NEW_HEADS); outputs at launch are bit-identical to no recycling
    recycle: bool = False
    # Observation format 29 (2026-11-20, Ironclad decision record 27; spec R3-格式29规格.md): record features 22-29
    # (blocked per record kind, numbered per kind) via feat_v29, candidate features 14-19 (in-combat and out-of-combat blocks) via cand_v29, both zero-init,
    # so old checkpoints load as usual and outputs are unchanged at launch. Frames of format 28 and earlier pad these columns with 0
    obs_v29: bool = False
    fh_detach: bool = False     # if true the readout head reads a detached copy of z (auxiliary loss doesn't reach the trunk)
    boss_potion_adapter: bool = False


# Oracle record codes: category (0-11) x order within category (0-3); subtype (rarity, upgraded, room type, etc., 0-31) has its own table. See features.collate_ragged
ORC_SLOTS, ORC_SUBS = 12 * 4, 32

# Position codes of pre-generated run content: after which act (3) x category (5) x order within category (8) x weak-pool slot (2); see features.fut_code
FUT_CODES = 3 * 5 * 8 * 2
RCY_C, RCY_S = 6, 4      # recycling features: 6 per candidate, 4 per step (PolicyValueNet._recycle)
V29_TF, V29_KINDS, V29_CF = 8, 16, 6     # format 29: 8 new record columns (blocked by record kind 0-15), 6 new candidate columns (in/out of combat blocks)


def packed_meta(core_idx: np.ndarray, core_mask: np.ndarray) -> dict:
    """Offsets and indices for packed attention (PolicyValueNet._attend_packed), computed in numpy in the collation thread and copied to GPU with the batch
    (2026-10-28, decision record 158): the forward no longer needs nonzero, total-length or max-length ops that force a host-GPU sync."""
    B = core_mask.shape[0]
    n = core_mask.sum(1).astype(np.int64)
    L = n + N_POOLS
    offsets = np.zeros(B + 1, np.int64); offsets[1:] = np.cumsum(L)
    rows, cols = np.nonzero(core_mask)
    return {"pk_offsets": offsets, "pk_len": L, "pk_core_tok": core_idx[rows, cols].astype(np.int64),
            "pk_dest_core": (offsets[rows] + cols).astype(np.int64),
            "pk_dest_pool": ((offsets[:-1] + n)[:, None] + np.arange(N_POOLS)).reshape(-1),
            "pk_seg": np.repeat(np.arange(B, dtype=np.int64), L), "pk_T": int(offsets[-1]), "pk_max": int(L.max(initial=N_POOLS))}


class PolicyValueNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.id_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.aux_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.kind_emb = nn.Embedding(cfg.n_kinds, d)
        self.zone_emb = nn.Embedding(cfg.n_zones, d)
        self.feat = nn.Linear(16, d)
        self.pool_emb = nn.Parameter(torch.zeros(N_POOLS, d))
        self.dec_emb = nn.Embedding(cfg.n_decisions, d)
        self.mode_emb = nn.Embedding(cfg.n_modes, d)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff_mult * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.act_emb = nn.Embedding(cfg.n_actions, d)
        self.cand_id_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.cand_feat = nn.Linear(4, d)
        self.none_ref = nn.Parameter(torch.zeros(d))
        self.cand_mlp = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        self.priv_proj = nn.Linear(d, d)
        self.value_mlp = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        # Registered last: old checkpoints' parameter order is unchanged, so the learner can give it a separate optimizer param group
        self.phi_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # Out-of-combat candidate head and value head (same structure as combat, so they can be copied from old checkpoints)
        self.cand_mlp_m = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        if cfg.boss_potion_adapter:
            self.boss_potion = nn.Sequential(nn.Linear(4 * d, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.boss_potion[-1].weight)
            nn.init.zeros_(self.boss_potion[-1].bias)
        self.value_mlp_m = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        # Embedding of the act Boss (and second Boss), added to the global record (before encoding, visible to all records). Zero-init:
        # outputs are identical when first added; the network gradually learns Boss-specific adjustments
        self.boss_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        nn.init.zeros_(self.boss_emb.weight)
        # Separate table for the second Boss (decision record 183): with a shared boss_emb sum, swapping the two Bosses would encode the same; zero-init, outputs unchanged at launch
        self.boss2_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        nn.init.zeros_(self.boss2_emb.weight)
        # Move intents (format 3): record embeddings go through an MLP into their monster, not attention. Last layer zero-init: outputs unchanged when first added
        self.move_in = nn.Linear(d, d)
        self.move_out = nn.Linear(d, d)
        nn.init.zeros_(self.move_out.weight); nn.init.zeros_(self.move_out.bias)
        # Format 9 (2026-10-27): record features 16-19 (hand damage and block after preview, Sly, Eternal; for global: ? room and potion drop chances)
        # and candidate features 4-7 (damage to target, hits, total damage, lethal) each through their own zero-init linear map: outputs identical to format 8 at launch
        self.feat_x = nn.Linear(4, d, bias=False)
        self.cand_feat_x = nn.Linear(4, d, bias=False)
        nn.init.zeros_(self.feat_x.weight); nn.init.zeros_(self.cand_feat_x.weight)
        # Content priors (content.py): a fixed static-attribute row per vocab ID, added to record ID and extra ID through a zero-init linear map
        names, table = content_table(cfg.vocab_size, enchant=cfg.content_enchant, upgrade=cfg.content_upgrade)
        self.content_names = tuple(names)       # feature names: saved with checkpoints (content_names) to align content_proj columns by name across game versions (content.remap_columns)
        self.register_buffer("content_table", torch.from_numpy(table), persistent=False)
        self.content_proj = nn.Linear(len(names), d, bias=False)
        nn.init.zeros_(self.content_proj.weight)
        # Format 10: creature record features 16-19 (end-of-turn preview: expected passive damage, HP plus block left, max further damage this turn, killable;
        # for the player: expected block and HP loss) through a separate zero-init linear map, not shared with cards / global in feat_x
        self.feat_c = nn.Linear(4, d, bias=False)
        nn.init.zeros_(self.feat_c.weight)
        # Pooling slot counts (since 2026-10-27): averaging loses "how many", so add log(1 + count) times a per-slot vector back; zero-init, outputs unchanged at launch
        self.pool_n = nn.Parameter(torch.zeros(N_POOLS, d))
        # Format 11 privileged info (value head only; policy outputs don't depend on it; the engine provides it only during training collection, decision record 161):
        # this act's pre-rolled next normal and elite fights (global record privileged features 0, 1, encounter vocab IDs), the monster's simulated next roll (move record with privileged feature 0 = 1).
        # Looked up in id_emb and each passed through a zero-init linear map into the value head's privileged pooling: value outputs identical to format 10 at launch
        self.priv_enc = nn.Linear(2 * d, d, bias=False)
        nn.init.zeros_(self.priv_enc.weight)
        self.priv_roll = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.priv_roll.weight)
        # Format 11 new features (power 2 display value, move 14 cards inserted, player 18-19 hand self-damage and extra block, all combat-counter features):
        # a separate zero-init linear map; the shared feat / feat_x / feat_c still see 0 in these positions
        self.feat_v11 = nn.Linear(20, d, bias=False)
        nn.init.zeros_(self.feat_v11.weight)
        # Format 13 new features (player combat counters 13-18: worst-case expected HP loss, enemies killable only via random targets, orb push-out and loop; route summary 16-19:
        # distance to rest site and shop, min elites and fights before the next rest site): a separate zero-init linear map, outputs identical to format 12 at launch
        self.feat_v13 = nn.Linear(20, d, bias=False)
        nn.init.zeros_(self.feat_v13.weight)
        # Format 14 (decision record 185): new relic 3-7 and combat-counter 19 features through a separate zero-init map (feat_v13's columns there were already trained by other kinds);
        # act encounter history added to the global record: counts via a zero-init map, latest normal and elite fight via zero-init embedding tables. Outputs unchanged at launch
        self.feat_v14 = nn.Linear(20, d, bias=False)
        nn.init.zeros_(self.feat_v14.weight)
        self.hist_lin = nn.Linear(3, d, bias=False)
        nn.init.zeros_(self.hist_lin.weight)
        self.hist_n_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.hist_e_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        nn.init.zeros_(self.hist_n_emb.weight); nn.init.zeros_(self.hist_e_emb.weight)
        # Format 15 (decision record 194): orb record 3 (passive triggers at end of turn, Gold-Plated Cables) via a separate zero-init map;
        # global record gets Bosses beaten / remaining this act (header 24, 25, aligning chain practice with full runs), also zero-init. Outputs unchanged at launch
        self.feat_v15 = nn.Linear(20, d, bias=False)
        nn.init.zeros_(self.feat_v15.weight)
        self.stage_lin = nn.Linear(2, d, bias=False)
        nn.init.zeros_(self.stage_lin.weight)
        # Divination (format 15): board cell records 16-19 (item size, cells left, unrevealed item list) via feat_v15;
        # divination candidates 4-7 (cells of revealed good items dug, items fully uncovered, curse, expected cells of unrevealed items) via a separate zero-init map (cand_feat_x's columns there were trained on play damage)
        self.cand_feat_v15 = nn.Linear(4, d, bias=False)
        nn.init.zeros_(self.cand_feat_v15.weight)
        # Encounter pool (format 15): three zero-init embedding tables per encounter, scaled by "chance of being next", "still in this round's bag", "times fought this act", added to the global record
        self.enc_next = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.enc_bag = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.enc_seen = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        for m in (self.enc_next, self.enc_bag, self.enc_seen):
            nn.init.zeros_(m.weight)
        # Format 16 (built only with cfg.obs_v16, all zero-init, outputs unchanged at launch):
        # draw_lin: can-draw-mid-play and free hand slots on the global record (decision record 204); feat_v16: option record 12-14 (future card type and rarity of potions,
        # pre-rest healing and actual extra HP from this rest); cand_feat_v16: buy candidates 4-7 (membership discount price, is membership card, shop sells membership card);
        # gain_gate: relic traded back from the relic trader, using the relic identity embedding aux_emb times this zero-init elementwise gate, added to the option record (decision record 205)
        if cfg.obs_v16:
            self.draw_lin = nn.Linear(2, d, bias=False)
            self.feat_v16 = nn.Linear(3, d, bias=False)
            self.cand_feat_v16 = nn.Linear(4, d, bias=False)
            self.gain_gate = nn.Parameter(torch.zeros(d))
            for m in (self.draw_lin, self.feat_v16, self.cand_feat_v16):
                nn.init.zeros_(m.weight)
        # Format 17 (built only with cfg.obs_v17, all zero-init, outputs unchanged at launch; decision record 209): shop_lin: shop removal count and next price on the global record;
        # pw_order: power record feature 7 (order in the owner's power list, removed from the original map); ret_gate: return-to-hand records (CARDMOD:RETURN_NEXT_TURN, power-kind, feature 19 = 1)
        # are multiplied elementwise by this zero-init gate before being added to their card
        if cfg.obs_v17:
            self.shop_lin = nn.Linear(2, d, bias=False)
            self.pw_order = nn.Linear(1, d, bias=False)
            self.ret_gate = nn.Parameter(torch.zeros(d))
            for m in (self.shop_lin, self.pw_order):
                nn.init.zeros_(m.weight)
        # Format 18 (cfg.obs_v18, decision record 210): v18_lin: unclaimed card rewards and next-turn draw on the global record; map_v18: map node 16-18
        # (real ? room odds, removed from the original map); bridge_gate: gate applied to reroll-pool records (CARDMOD:BRIDGE_POOL, power-kind, feature 18 = 1) before adding to their card
        if cfg.obs_v18:
            self.v18_lin = nn.Linear(2, d, bias=False)
            self.map_v18 = nn.Linear(3, d, bias=False)
            self.bridge_gate = nn.Parameter(torch.zeros(d))
            for m in (self.v18_lin, self.map_v18):
                nn.init.zeros_(m.weight)
        # Format 19 (cfg.obs_v19, decision record 227): cand_v19: candidate features 8-11; v19_lin: header 32, 33 on the global record;
        # shop_gate: gate applied to unaffordable shop item records (power-kind, feature 17 = 1, attached to the global record) before adding to it;
        # feat_v19: event option record 8-11, 16-19 (the whole event's DynamicVars, the numbers the game UI merges into option text)
        if cfg.obs_v19:
            self.cand_v19 = nn.Linear(4, d, bias=False)
            self.v19_lin = nn.Linear(2, d, bias=False)
            self.shop_gate = nn.Parameter(torch.zeros(d))
            self.feat_v19 = nn.Linear(8, d, bias=False)
            for m in (self.cand_v19, self.v19_lin, self.feat_v19):
                nn.init.zeros_(m.weight)
        # Format 26 (cfg.obs_v26): candidate features 12, 13, zero-init
        if cfg.obs_v26:
            self.cand_v26 = nn.Linear(2, d, bias=False)
            nn.init.zeros_(self.cand_v26.weight)
        # Format 27 (cfg.obs_v27): record features 20, 21 (hand gold / red glow), zero-init
        if cfg.obs_v27:
            self.feat_v27 = nn.Linear(2, d, bias=False)
            nn.init.zeros_(self.feat_v27.weight)
        # Let identity and attributes interact before pooling (2026-10-29, decision record 181): record embeddings are linear sums of identity, enchantment and numeric maps,
        # so after adding powers to creatures and averaging piles and relics, "which card has which enchantment, which power has how many stacks" is lost (swapping enchantments of two cards or stacks of two powers leaves the pool unchanged).
        # Powers (incl. card afflictions) pass through a small residual network before being added to their owner, and records before entering pooling slots (output layer zero-init: outputs unchanged at launch)
        self.bind_pw_in, self.bind_pw_out = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        self.bind_pool_in, self.bind_pool_out = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        for m in (self.bind_pw_out, self.bind_pool_out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # Pre-generated run content (decision record 259, value head only): each record uses its own small embedding table (not the policy's id_emb) plus position code, a small network, per-step averaging,
        # then a zero-init linear map into the value head's privileged pooling: value outputs identical at launch. Registered last so old checkpoints' parameter order is unchanged
        if cfg.future_content:
            self.fut_emb = nn.Embedding(cfg.vocab_size, 64, padding_idx=0)
            self.fut_slot = nn.Embedding(FUT_CODES, 32)
            self.fut_in = nn.Linear(96, d)
            self.fut_out = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.fut_out.weight)
        # Oracle records (decision record 280, value head only): same approach as pre-generated run content -- own small embedding table, category and order, subtype, small network, per-step averaging,
        # then a zero-init linear map into the value head's privileged pooling
        if cfg.oracle:
            self.orc_emb = nn.Embedding(cfg.vocab_size, 64, padding_idx=0)
            self.orc_slot = nn.Embedding(ORC_SLOTS, 32)
            self.orc_sub = nn.Embedding(ORC_SUBS, 16)
            self.orc_in = nn.Linear(112, d)
            self.orc_out = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.orc_out.weight)
        # Categorical value heads (decision record 261): one for combat and one out of combat, same structure as the scalar value head with hl_bins logits; hidden layers copied from the scalar head when loading old checkpoints (load_state),
        # output layer zero (uniform distribution). Named with a value_ prefix: the value probe's shared gradients exclude them
        if cfg.value_hl:
            K = cfg.hl_bins
            self.value_hl = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, K))
            self.value_hl_m = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, K))
            for m in (self.value_hl, self.value_hl_m):
                nn.init.zeros_(m[2].weight); nn.init.zeros_(m[2].bias)
            edges = torch.linspace(cfg.hl_min, cfg.hl_max, K + 1)
            self.register_buffer("hl_edges", edges, persistent=False)
            self.register_buffer("hl_centers", (edges[:-1] + edges[1:]) / 2, persistent=False)
            self.register_buffer("hl_beta", torch.zeros(()))     # saved in checkpoints and sent to actors with weights; excluded from the EMA (train.py)
        if cfg.combat_aux:
            self.value_aux = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2))
        if cfg.future_head:     # candidate-conditioned future readout head (see ModelConfig.future_head)
            self.fh_pred = nn.Sequential(nn.Linear(4 * d, d // 2), nn.GELU(), nn.Linear(d // 2, cfg.fh_dims))
            self.fh_res = nn.Sequential(nn.Linear(cfg.fh_dims, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.fh_res[2].weight); nn.init.zeros_(self.fh_res[2].bias)
        if cfg.obs_v29:         # format 29 new columns (see ModelConfig.obs_v29): zero-init, own param group in the learner, not given to Muon (muon.select excludes _v29 by name)
            self.feat_v29 = nn.Linear(V29_TF * V29_KINDS, d)
            self.cand_v29 = nn.Linear(2 * V29_CF, d)
            for m in (self.feat_v29, self.cand_v29):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        if cfg.recycle:         # recycling (see ModelConfig.recycle): four zero-init linear layers (inputs only 4-6 dims, not given to Muon)
            self.rcy_a, self.rcy_b, self.rcy_c = nn.Linear(RCY_C, d), nn.Linear(RCY_C, d), nn.Linear(RCY_C, d)
            self.rcy_p = nn.Linear(RCY_S, d)
            for m in (self.rcy_a, self.rcy_b, self.rcy_c, self.rcy_p):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # Extended out-of-combat attention (decision record 262): kind embeddings for kinds 16-19 (small random init); collation default follows config and is re-checked in forward
        if cfg.macro_attend:
            self.kind_x = nn.Embedding(4, d)
            nn.init.normal_(self.kind_x.weight, std=0.02)
        _features.ATTEND = cfg.macro_attend
        # Learner speedup (2026-10-27, decision record 144; offline benchmarks in tools/learner_bench.py, decision record 141): with fast=True attention becomes "packed variable-length"
        # (all samples' records concatenated, per-record layers computed in one go, attention via nested-tensor SDPA, no grouping or padding), and row gathers use index_select
        # (backward is index_add instead of the sorting indexing_backward). Mathematically equivalent to the original (~1e-5 difference in fp32), GPU only.
        # Not a parameter, not checkpointed; the learner enables it via cfg.learner_fast, actors and eval keep the original implementation
        self.fast = False

    def _take(self, t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Gather rows by index: index_select when fast, else indexing (same result, different backward)."""
        return torch.index_select(t, 0, idx) if self.fast else t[idx]

    def _embed_tokens(self, b: dict) -> torch.Tensor:
        """Project per-token features shared by both passes of a recycled decision."""
        ti = b["tok_ints"]
        kind, ids, zone, _owner, aux = ti.unbind(-1)
        vs = self.cfg.vocab_size
        # Format 27 record features 20, 21 are split off first (regardless of obs_v27); later maps only see 0-19; when off these columns feed no map
        tf, tf27 = b["tok_feats"][:, :20], b["tok_feats"][:, 20:22]
        tf, tf15 = _split_v15(tf, kind)
        if self.cfg.obs_v16:
            tf, tf16 = _split_v16(tf, kind)
        if self.cfg.obs_v17:
            tf, tf17 = _split_v17(tf, kind)
        if self.cfg.obs_v18:
            tf, tf18 = _split_v18(tf, kind)
        tf, tf19 = _split_v19(tf, kind)     # always split regardless of obs_v19: when off these columns feed no map (old models' outputs on format-19 frames unchanged)
        tf, tf14 = _split_v14(tf, kind)
        tf, tf13 = _split_v13(tf, kind)
        tf, tf_new = _split_v11(tf, kind)
        content = self._content()
        # Gather rows by ID with F.embedding: the backward sorts by ID and accumulates, avoiding atomic-add contention on high-frequency IDs like Strike and Defend (which once slowed GPU learning by 60%)
        e = (self.id_emb(ids.clamp(0, vs - 1)) + self.aux_emb(aux.clamp(0, vs - 1)) + self.kind_emb(kind.clamp(0, self.cfg.n_kinds - 1))
             + self.zone_emb(zone.clamp(0, self.cfg.n_zones - 1)) + self.feat(tf[:, :16]) + self._feat_tail(tf, kind)
             + (F.embedding(ids.clamp(0, vs - 1), content) + F.embedding(aux.clamp(0, vs - 1), content)).to(tf.dtype))     # [S, d]
        # Format 11 new features use a separate zero-init map; combat-counter records (kind 15) use only it plus the kind embedding (that row zeroed on upgrade), so outputs match format 10 at launch
        v11 = self.feat_v11(tf_new).to(e.dtype)
        e = torch.where((kind == COMBAT_STAT)[:, None], v11 + self.kind_emb(kind.clamp(0, self.cfg.n_kinds - 1)).to(e.dtype), e + v11)
        if self.cfg.macro_attend:       # kinds 16+ previously took kind 15's (combat counter) embedding; switch to their own
            ext = kind >= self.cfg.n_kinds
            e = torch.where(ext[:, None], e - self.kind_emb(kind.clamp(0, self.cfg.n_kinds - 1)).to(e.dtype)
                            + self.kind_x((kind - self.cfg.n_kinds).clamp(0, 3)).to(e.dtype), e)
        e = e + self.feat_v13(tf13).to(e.dtype) + self.feat_v14(tf14).to(e.dtype) + self.feat_v15(tf15).to(e.dtype)
        if self.cfg.obs_v16:
            e = e + self.feat_v16(tf16[:, 12:15]).to(e.dtype)
            if b.get("gain_tok") is not None and b["gain_tok"].numel():
                e = e.index_add(0, b["gain_tok"], (self.aux_emb(b["gain_id"].clamp(0, vs - 1)) * self.gain_gate).to(e.dtype))
        if self.cfg.obs_v17:
            e = e + self.pw_order(tf17[:, 7:8]).to(e.dtype)
        if self.cfg.obs_v18:
            e = e + self.map_v18(tf18[:, 16:19]).to(e.dtype)
        if self.cfg.obs_v19:
            e = e + self.feat_v19(torch.cat([tf19[:, 8:12], tf19[:, 16:20]], -1)).to(e.dtype)
        if self.cfg.obs_v27 and tf27.shape[1] == 2:
            e = e + self.feat_v27(tf27).to(e.dtype)
        if self.cfg.obs_v29 and b["tok_feats"].shape[1] >= 22 + V29_TF:     # format 29: record columns 22-29 go into the block for their record kind
            tf29 = b["tok_feats"][:, 22:22 + V29_TF]
            kb = F.one_hot(kind.clamp(0, V29_KINDS - 1), V29_KINDS).to(tf29.dtype) * (kind < V29_KINDS).to(tf29.dtype)[:, None]
            e = e + self.feat_v29((kb[:, :, None] * tf29[:, None, :]).reshape(tf29.shape[0], -1)).to(e.dtype)
        gb = b["glob_boss"].clamp(0, vs - 1)
        gl = b["glob_last"].clamp(0, vs - 1)
        e = e.index_add(0, b["glob_tok"], (self.boss_emb(gb).sum(1) + self.boss2_emb(gb[:, 1]) + self.hist_lin(b["glob_hist"])
                                         + self.hist_n_emb(gl[:, 0]) + self.hist_e_emb(gl[:, 1]) + self.stage_lin(b["glob_stage"])
                                         + (self.draw_lin(b["glob_draw"]) if self.cfg.obs_v16 else 0)
                                         + (self.shop_lin(b["glob_shop"]) if self.cfg.obs_v17 else 0)
                                         + (self.v18_lin(b["glob_v18"]) if self.cfg.obs_v18 else 0)
                                         + (self.v19_lin(b["glob_v19"]) if self.cfg.obs_v19 and b.get("glob_v19") is not None else 0)).to(e.dtype))
        return e

    def _encode(self, b: dict, rec: dict | None = None, token_embeddings: torch.Tensor | None = None):
        # Each pass still computes its own encounter, power and move reductions before attention.
        e = self._embed_tokens(b) if token_embeddings is None else token_embeddings
        kind = b["tok_ints"][:, 0]
        if b.get("enc_src") is not None and b["enc_src"].numel():
            es = b["enc_src"]
            eid = b["tok_ints"][:, 1][es].clamp(0, self.cfg.vocab_size - 1)
            ef = b["tok_feats"][es]
            e = e.index_add(0, b["enc_dst"], (self.enc_next(eid) * ef[:, 5:6] + self.enc_bag(eid) * ef[:, 4:5] + self.enc_seen(eid) * ef[:, 3:4]).to(e.dtype))
        d = e.shape[1]
        B, K = b["core_idx"].shape

        # Powers added to their creature; move intents to their monster (both computed from pre-addition record embeddings)
        mv = self.move_out(F.gelu(self.move_in(self._take(e, b["mv_src"])))).to(e.dtype)   # under the learner's bf16 autocast the MLP outputs bf16; index_add needs matching dtype
        pw = self._take(e, b["pw_src"])
        pw = pw + self.bind_pw_out(F.gelu(self.bind_pw_in(pw))).to(e.dtype)
        if self.cfg.obs_v17:
            ps = b["pw_src"]
            ret = (kind[ps] == POWER) & (b["tok_feats"][ps, 19] > 0)
            pw = torch.where(ret[:, None], pw * self.ret_gate.to(pw.dtype), pw)
        if self.cfg.obs_v18:
            ps = b["pw_src"]
            bridge = (kind[ps] == POWER) & (b["tok_feats"][ps, 18] > 0)
            pw = torch.where(bridge[:, None], pw * self.bridge_gate.to(pw.dtype), pw)
        # Format 19: unaffordable shop item records (power-kind, feature 17 = 1): multiplied by a zero-init gate with obs_v19, ignored otherwise
        ps = b["pw_src"]
        locked = (kind[ps] == POWER) & (b["tok_feats"][ps, 17] > 0)
        pw = torch.where(locked[:, None], pw * self.shop_gate.to(pw.dtype) if self.cfg.obs_v19 else torch.zeros_like(pw), pw)
        e = e.index_add(0, b["pw_dst"], pw).index_add(0, b["mv_dst"], mv)
        if rec is not None:     # recycling: candidate-referenced records get the first pass's view of those candidates
            e = e.index_add(0, rec["tok"], rec["tok_add"].to(e.dtype))

        # Pooling slots: each record goes through a small network first, then averaged
        pt = self._take(e, b["pool_tok"])
        pt = pt + self.bind_pool_out(F.gelu(self.bind_pool_in(pt))).to(e.dtype)
        sums = e.new_zeros(B * N_POOLS, d).index_add_(0, b["pool_dst"], pt).view(B, N_POOLS, d)
        pools = (sums / b["pool_cnt"][..., None].clamp(min=1) + self.pool_emb
                 + (torch.log1p(b["pool_cnt"])[..., None] * self.pool_n).to(sums.dtype))
        if rec is not None:     # recycling: the step's first-pass distribution stats are added to each pooling slot (entering attention)
            pools = pools + rec["pool"][:, None, :].to(pools.dtype)
        if self.fast and e.is_cuda:
            return self._attend_packed(b, e, pools)

        # Attention: core records + pooling slots, grouped by core count with each group padded only to its own longest.
        # Context reprs are stored per record as [S, d] (rows of non-core records are 0 and never referenced), not padded to [B, K, d] by the batch's max core count:
        # map decisions have 80+ core records and are only 3% of samples, yet would inflate the batch's padded tensor several times (measured more than 2x slower learning)
        no_pad = torch.zeros(B, N_POOLS, dtype=torch.bool, device=e.device)
        g = e.new_zeros(B, d); pos, val = [], []
        positions = b.get("core_positions")
        for group, (idx, kg) in enumerate(b["groups"]):
            ci, cm = b["core_idx"][idx, :kg], b["core_mask"][idx, :kg]
            x = torch.cat([e[ci], pools[idx]], 1)
            pad = torch.cat([~cm, no_pad[idx]], 1)
            h = self.norm(self.encoder(x, src_key_padding_mask=pad))
            valid = (~pad).to(h.dtype)[..., None]
            select = cm if positions is None else positions[group].unbind(0)
            pos.append(ci[select]); val.append(h[:, :kg][select])
            # .to(g.dtype): no-op in fp32; under bf16 / fp16 inference autocast h is half precision and g fp32, and index_put needs matching dtypes
            g = g.index_put((idx,), ((h * valid).sum(1) / valid.sum(1).clamp(min=1)).to(g.dtype))
        val = torch.cat(val)
        ctx = val.new_zeros(e.shape[0], d).index_put((torch.cat(pos),), val)
        g = g + self.dec_emb(b["decision"].clamp(0, self.cfg.n_decisions - 1)) + self.mode_emb(b["mode"].clamp(0, self.cfg.n_modes - 1))
        return e, ctx, g

    def _attend_packed(self, b: dict, e: torch.Tensor, pools: torch.Tensor):
        """Packed variable-length attention (fast): sample i's sequence = its core records (in core_idx order) + N_POOLS pooling slots, concatenated across samples as [total, d];
        norms, projections and FFN computed per record in one go, attention via jagged nested-tensor scaled_dot_product_attention so each sample attends only to its own records.
        Equivalent to _encode's grouped, padded approach (incl. post-encoding norm and global repr as the mean over all valid records)."""
        d = e.shape[1]
        B = b["core_idx"].shape[0]
        if "pk_offsets" in b:       # precomputed on CPU by the collation thread (packed_meta), so no nonzero / total-length host syncs in forward
            offsets, L, core_tok, dest_core, dest_pool, seg = (b[k] for k in ("pk_offsets", "pk_len", "pk_core_tok", "pk_dest_core", "pk_dest_pool", "pk_seg"))
            T, max_len = b["pk_T"], b["pk_max"]
        else:
            cm = b["core_mask"]
            n = cm.sum(1)
            L = n + N_POOLS
            offsets = torch.zeros(B + 1, dtype=torch.long, device=e.device)
            offsets[1:] = torch.cumsum(L, 0)
            rows, cols = cm.nonzero(as_tuple=True)
            core_tok = b["core_idx"][rows, cols]
            dest_core = offsets[rows] + cols
            dest_pool = ((offsets[:-1] + n)[:, None] + torch.arange(N_POOLS, device=e.device)).reshape(-1)
            T = int(offsets[-1]); max_len = None
            seg = torch.repeat_interleave(torch.arange(B, device=e.device), L, output_size=T)
        x = (e.new_zeros(T, d).index_copy(0, dest_core, torch.index_select(e, 0, core_tok))
             .index_copy(0, dest_pool, pools.reshape(-1, d).to(e.dtype)))
        H = self.cfg.heads
        dh = d // H
        for layer in self.encoder.layers:       # same computation as nn.TransformerEncoderLayer(norm_first=True, relu activation, no dropout)
            h = layer.norm1(x)
            qkv = F.linear(h, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).view(T, 3, H, dh)
            q, k, v = (torch.nested.nested_tensor_from_jagged(qkv[:, j], offsets, min_seqlen=N_POOLS if max_len else None, max_seqlen=max_len).transpose(1, 2)
                       for j in range(3))
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).values().reshape(T, d)
            x = x + layer.self_attn.out_proj(o)
            x = x + layer.linear2(F.relu(layer.linear1(layer.norm2(x))))
        x = self.norm(x)
        g = x.new_zeros(B, d).index_add_(0, seg, x) / L[:, None].to(x.dtype)
        ctx = x.new_zeros(e.shape[0], d).index_copy(0, core_tok, torch.index_select(x, 0, dest_core))
        g = g + self.dec_emb(b["decision"].clamp(0, self.cfg.n_decisions - 1)) + self.mode_emb(b["mode"].clamp(0, self.cfg.n_modes - 1))
        return e, ctx, g

    def _cand_tail(self, x: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Candidate features 4-7: divination candidates use cand_feat_v15 (format 15), buy candidates cand_feat_v16 (format 16, with obs_v16), others cand_feat_x (format 9, play damage preview)."""
        mg = (act == MINIGAME_CELL)[:, None].to(x.dtype)
        if not self.cfg.obs_v16:
            return self.cand_feat_x(x * (1 - mg)) + self.cand_feat_v15(x * mg)
        buy = (act == BUY)[:, None].to(x.dtype)
        return self.cand_feat_x(x * (1 - mg - buy)) + self.cand_feat_v15(x * mg) + self.cand_feat_v16(x * buy)

    def _feat_tail(self, tf: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
        """Record features 16-19: creature records use feat_c (format 10), others feat_x (format 9)."""
        x = tf[:, 16:20]
        cr = (kind == 2)[:, None].to(x.dtype)       # TokenKind.CREATURE
        return self.feat_x(x * (1 - cr)) + self.feat_c(x * cr)

    def _content(self) -> torch.Tensor:
        """Whole content-prior table after projection [vocab, d]: projecting the table then gathering by ID is cheaper than per record. Without grad (actor / eval inference) it is cached per weights
        and not recomputed if weights are unchanged (load_state's in-place copy bumps _version)."""
        w = self.content_proj.weight
        if torch.is_grad_enabled():
            return self.content_proj(self.content_table.to(w.dtype))
        key = (w.data_ptr(), w._version, w.dtype, w.device)
        if getattr(self, "_content_key", None) != key:
            self._content_cache = self.content_proj(self.content_table.to(w.dtype))
            self._content_key = key
        return self._content_cache

    def deck_score(self, b: dict) -> torch.Tensor:
        """Deck-scoring logits (sigmoid gives the 0-1 Boss score prediction); b should consist of deck_view states."""
        return self.phi_mlp(self._encode(b)[2]).squeeze(-1)

    def forward(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """b is the result of Batch.to(); records and candidates are batch-concatenated 1D sequences, see features.py."""
        return self.forward_phi(b)[:2]

    def forward_phi(self, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Also returns per-row deck-scoring logits: actors batch state views together with decisions so the encoder runs only once."""
        return self.forward_all(b)[:3]

    # 2026-11-16 (Fool decision record 26): forward_all keeps its pre-engine-switch form and does not call _infer_policy / _cand_logits / _value_in below.
    # When the state-cloning branch split it into those functions, the learner's torch.compile (dynamic=True, packed attention) produced a backward with
    # non-finite grads at the trunk's last norm (9 of 12 minibatches on the same data; all finite uncompiled), skipping 60-70% of gradient steps per version. The split is kept only for inference-only forward_infer.
    def _potion_adjustment(self, b: dict, candidates: torch.Tensor) -> torch.Tensor:
        eligible = b["act3_boss_combat"][b["cand_step"]] & (b["cand_ints"][:, 0] == ActionKind.USE_POTION)
        adjustment = 2 * torch.tanh(self.boss_potion(candidates.detach()).squeeze(-1) / 2)
        return torch.where(eligible, adjustment, torch.zeros_like(adjustment))

    def forward_all(self, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """forward_phi plus extra outputs for the learner (decision record 261): v_scalar scalar value head, hl_logits categorical value head, aux combat auxiliary heads (omitted if off)."""
        if bool(b.get("attend", False)) != self.cfg.macro_attend:
            raise RuntimeError(f"batch out-of-combat attention extension (attend={b.get('attend', False)}) does not match network config macro_attend={self.cfg.macro_attend} (decision record 262)")
        rec = self._recycle(b) if self.cfg.recycle else None
        e, ctx, g = self._encode(b, rec)
        d = e.shape[1]
        B, K = b["core_idx"].shape
        vs = self.cfg.vocab_size

        # Candidate scores: references to core records use their context repr, otherwise the record's own embedding
        ref_table = torch.cat([ctx.to(e.dtype), e], 0)                            # [2S, d]
        def gather_ref(idx):
            return torch.where((idx >= 0)[:, None], self._take(ref_table, idx.clamp(min=0)), self.none_ref)
        ci = b["cand_ints"]
        ha, hb = gather_ref(b["cand_a"]), gather_ref(b["cand_b"])
        act = self.act_emb(ci[:, 0].clamp(0, self.cfg.n_actions - 1)) + self.cand_id_emb(ci[:, 3].clamp(0, vs - 1)) + self.cand_feat(b["cand_feats"][:, :4]) + self._cand_tail(b["cand_feats"][:, 4:8], ci[:, 0])
        if self.cfg.obs_v19 and b["cand_feats"].shape[1] >= 12:
            act = act + self.cand_v19(b["cand_feats"][:, 8:12])
        if self.cfg.obs_v26 and b["cand_feats"].shape[1] >= 14:
            act = act + self.cand_v26(b["cand_feats"][:, 12:14])
        if rec is not None:     # recycling: the candidate's own action embedding gets the first pass's view of it
            act = act + rec["cand"].to(act.dtype)
        act = act + self._cand_v29(b, act)
        zc = torch.cat([ha, hb, act, self._take(g, b["cand_step"])], -1)
        cmac = b["macro"][b["cand_step"]]
        score = _split(self.cand_mlp, self.cand_mlp_m, zc, cmac)
        fh = None
        if self.cfg.future_head:    # future readout head: detached readouts go through fh_res onto combat candidate scores (not out-of-combat candidates)
            fh = self.fh_pred(zc.detach() if self.cfg.fh_detach else zc)
            res = self.fh_res(fh.detach()).squeeze(-1)
            score = score + torch.where(cmac, torch.zeros_like(res), res).to(score.dtype)
        if self.cfg.boss_potion_adapter:
            score = score + self._potion_adjustment(b, zc).to(score.dtype)
        logits = score.new_full((B, b["width"]), float("-inf")).index_put((b["cand_step"], b["cand_slot"]), score)
        # Rows without candidates (finished games) keep one placeholder to avoid an all -inf row
        logits = torch.where((~b["has_cand"])[:, None] & (torch.arange(logits.shape[1], device=e.device) == 0), 0.0, logits)

        # Value: global repr + privileged pooling of the draw-pile top (weighted by true position, top weighted most)
        top = e.new_zeros(B, d).index_add_(0, b["draw_step"], self._take(e, b["draw_tok"]) * b["draw_w"][:, None]) / b["draw_wsum"][:, None]
        priv = self.priv_proj(top)
        if b.get("priv_enc") is not None:      # format 11 privileged: pre-rolled encounters, roll simulation (value head only)
            pe = self.id_emb(b["priv_enc"].clamp(0, vs - 1)).reshape(-1, 2 * d)
            priv = priv.index_add(0, b["priv_enc_step"], self.priv_enc(pe).to(priv.dtype))
            pr = self.id_emb(self._take(b["tok_ints"][:, 1], b["roll_tok"]).clamp(0, vs - 1))
            priv = priv.index_add(0, b["roll_step"], self.priv_roll(pr).to(priv.dtype))
        if self.cfg.future_content and b.get("fut_tok") is not None and b["fut_tok"].numel():     # pre-generated run content (decision record 259)
            fid = self._take(b["tok_ints"][:, 1], b["fut_tok"]).clamp(0, vs - 1)
            h = F.gelu(self.fut_in(torch.cat([self.fut_emb(fid), self.fut_slot(b["fut_code"].clamp(0, FUT_CODES - 1))], -1)))
            pooled = h.new_zeros(B, h.shape[1]).index_add_(0, b["fut_step"], h * b["fut_w"][:, None].to(h.dtype))      # per-step average
            priv = priv + self.fut_out(pooled).to(priv.dtype)
        if self.cfg.oracle and b.get("orc_tok") is not None and b["orc_tok"].numel():       # oracle records (decision record 280)
            oid = self._take(b["tok_ints"][:, 1], b["orc_tok"]).clamp(0, vs - 1)
            h = F.gelu(self.orc_in(torch.cat([self.orc_emb(oid), self.orc_slot(b["orc_slot"].clamp(0, ORC_SLOTS - 1)),
                                              self.orc_sub(b["orc_sub"].clamp(0, ORC_SUBS - 1))], -1)))
            pooled = h.new_zeros(B, h.shape[1]).index_add_(0, b["orc_step"], h * b["orc_w"][:, None].to(h.dtype))
            priv = priv + self.orc_out(pooled).to(priv.dtype)
        # Boss practice can optimize the full-run policy while keeping its
        # combat-reward critic in combat mode. Mode embeddings are added after
        # the encoder; this substitution does not change the policy logits.
        value_mode = b.get("value_mode")
        vg = (g if value_mode is None else g +
              self.mode_emb(value_mode.clamp(0, self.cfg.n_modes - 1)) -
              self.mode_emb(b["mode"].clamp(0, self.cfg.n_modes - 1)))
        x = torch.cat([vg, priv], -1)
        value = _split(self.value_mlp, self.value_mlp_m, x, b["macro"])
        extra = {}
        if self.cfg.value_hl:
            z = _split(self.value_hl, self.value_hl_m, x.detach() if self.cfg.hl_detach else x, b["macro"], self.cfg.hl_bins)
            v_hl = z.float().softmax(-1) @ self.hl_centers
            extra["v_scalar"], extra["hl_logits"] = value, z
            value = value + self.hl_beta.to(value.dtype) * (v_hl.to(value.dtype) - value)     # bit-identical to the scalar head when hl_beta is 0
        if self.cfg.combat_aux:
            extra["aux"] = self.value_aux(x)
        if fh is not None:
            extra["fh"] = fh        # [candidate rows, fh_dims], row order as cand_step / cand_slot
        extra["g"] = g      # trunk global repr (the sure-win outcome heads read a detached copy, see CombatOutcomeHeads)
        if rec is not None:
            extra["rcy_l1"] = rec["l1"]     # first-pass logits (the learner logs "how much recycling changed")
        return logits, value, self.phi_mlp(g).squeeze(-1), extra

    def _infer_policy(self, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if bool(b.get("attend", False)) != self.cfg.macro_attend:
            raise RuntimeError(f"batch out-of-combat attention extension (attend={b.get('attend', False)}) does not match network config macro_attend={self.cfg.macro_attend} (decision record 262)")
        embeddings = self._embed_tokens(b)
        rec = self._recycle(b, embeddings) if self.cfg.recycle else None
        e, ctx, g = self._encode(b, rec, token_embeddings=embeddings)
        logits, _ = self._cand_logits(b, e, ctx, g, None if rec is None else rec["cand"])
        return logits, e, g

    def policy_logits(self, b: dict) -> torch.Tensor:
        """Score actions without evaluating the critic. Gradients follow the ordinary policy path."""
        return self._infer_policy(b)[0]

    def forward_infer(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference-only forward (search, eval; 2026-11-16, tools/pimc_infer.py): only policy logits and value, bit-identical to those outputs of forward.
        Skips learner-only outputs like deck scoring and combat auxiliary heads; the categorical value head is computed only when hl_beta != 0 (when 0, value + 0 x (v_hl − value) is just value).
        Whether hl_beta is 0 is read once by infer_ready() (each GPU read forces a sync); without infer_ready the categorical head is computed as usual."""
        logits, e, g = self._infer_policy(b)
        x = self._value_in(b, e, g)
        value = _split(self.value_mlp, self.value_mlp_m, x, b["macro"])
        if self.cfg.value_hl and not getattr(self, "_hl_zero", False):
            z = _split(self.value_hl, self.value_hl_m, x, b["macro"], self.cfg.hl_bins)
            v_hl = z.float().softmax(-1) @ self.hl_centers
            value = value + self.hl_beta.to(value.dtype) * (v_hl.to(value.dtype) - value)
        return logits, value

    def infer_ready(self) -> "PolicyValueNet":
        """Call once before inference (and again after weights change): records whether hl_beta is 0 so forward_infer can skip the categorical value head."""
        self._hl_zero = bool(not self.cfg.value_hl or float(self.hl_beta) == 0.0)
        return self

    def _cand_v29(self, b: dict, act: torch.Tensor):
        """Format 29 candidate columns 14-19 (ModelConfig.obs_v29): one block in combat and one out (by whether the row is an out-of-combat decision), added to the action embedding via cand_v29; 0 when off."""
        if not self.cfg.obs_v29 or b["cand_feats"].shape[1] < 14 + V29_CF:
            return 0
        cf29 = b["cand_feats"][:, 14:14 + V29_CF]
        mac = b["macro"][b["cand_step"]].to(cf29.dtype)[:, None]
        return self.cand_v29(torch.cat([cf29 * (1 - mac), cf29 * mac], -1)).to(act.dtype)

    def _recycle(self, b: dict, token_embeddings: torch.Tensor | None = None) -> dict:
        """First recycling pass (ModelConfig.recycle): run encoding and candidate scoring without gradients to get recycling features; returns the second-pass additions (through zero-init rcy_ layers, with grad)
        and the first-pass logits. Per candidate 6 dims: prob, log prob / 8, gap to the step's top score / 8, is the step's top choice, step entropy, step max prob;
        per step 4 dims: entropy, max prob, top-2 prob gap, ln(candidates) / 3. All derived only from the policy's own outputs (value not recycled, see ModelConfig.recycle).
        No boolean indexing (forces a host sync): unreferenced candidates multiply their addition by 0 and add it to record 0."""
        with torch.no_grad():
            e1, ctx1, g1 = self._encode(b, token_embeddings=token_embeddings)
            lg1, _ = self._cand_logits(b, e1, ctx1, g1, final_pass=False)
            lg = lg1.float()
            lp = torch.log_softmax(lg, -1)
            p = lp.exp()
            ent = -torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(-1)
            top = p.topk(min(2, p.shape[1]), -1).values
            p1 = top[:, 0]
            p2 = top[:, 1] if top.shape[1] > 1 else torch.zeros_like(p1)
            ncand = torch.isfinite(lg).sum(-1).clamp(min=1).float()
            fs = torch.stack([ent, p1, p1 - p2, torch.log(ncand) / 3], -1)
            cs, sl = b["cand_step"], b["cand_slot"]
            pc = p[cs, sl]
            fc = torch.stack([pc, lp[cs, sl].clamp(min=-20.0) / 8, (lg[cs, sl] - lg.max(-1).values[cs]).clamp(min=-20.0) / 8,
                              (pc >= p1[cs] - 1e-6).float(), ent[cs], p1[cs]], -1)
            S = e1.shape[0]
            a, bb = b["cand_a"], b["cand_b"]
            va, vb = (a >= 0)[:, None].float(), (bb >= 0)[:, None].float()
            tok = torch.cat([torch.where(a >= 0, a % S, torch.zeros_like(a)), torch.where(bb >= 0, bb % S, torch.zeros_like(bb))])
        add = torch.cat([self.rcy_a(fc) * va, self.rcy_b(fc) * vb])
        return {"tok": tok, "tok_add": add, "pool": self.rcy_p(fs), "cand": self.rcy_c(fc), "l1": lg1.detach()}

    def _cand_logits(self, b: dict, e: torch.Tensor, ctx: torch.Tensor, g: torch.Tensor, cand_add: torch.Tensor | None = None, final_pass: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Candidate scores -> [B, width] logits (-inf where absent), plus future readout head readouts (None when off)."""
        B, K = b["core_idx"].shape
        vs = self.cfg.vocab_size

        # Candidate scores: references to core records use their context repr, otherwise the record's own embedding
        ref_table = torch.cat([ctx.to(e.dtype), e], 0)                            # [2S, d]
        def gather_ref(idx):
            return torch.where((idx >= 0)[:, None], self._take(ref_table, idx.clamp(min=0)), self.none_ref)
        ci = b["cand_ints"]
        ha, hb = gather_ref(b["cand_a"]), gather_ref(b["cand_b"])
        act = self.act_emb(ci[:, 0].clamp(0, self.cfg.n_actions - 1)) + self.cand_id_emb(ci[:, 3].clamp(0, vs - 1)) + self.cand_feat(b["cand_feats"][:, :4]) + self._cand_tail(b["cand_feats"][:, 4:8], ci[:, 0])
        if self.cfg.obs_v19 and b["cand_feats"].shape[1] >= 12:
            act = act + self.cand_v19(b["cand_feats"][:, 8:12])
        if self.cfg.obs_v26 and b["cand_feats"].shape[1] >= 14:
            act = act + self.cand_v26(b["cand_feats"][:, 12:14])
        if cand_add is not None:    # second recycling pass (forward_infer)
            act = act + cand_add.to(act.dtype)
        act = act + self._cand_v29(b, act)
        zc = torch.cat([ha, hb, act, self._take(g, b["cand_step"])], -1)
        cmac = b["macro"][b["cand_step"]]
        score = _split(self.cand_mlp, self.cand_mlp_m, zc, cmac, rows=b.get("candidate_rows"))
        fh = None
        if self.cfg.future_head:    # future readout head: detached readouts go through fh_res onto combat candidate scores (not out-of-combat candidates)
            fh = self.fh_pred(zc.detach() if self.cfg.fh_detach else zc)
            res = self.fh_res(fh.detach()).squeeze(-1)
            score = score + torch.where(cmac, torch.zeros_like(res), res).to(score.dtype)
        if self.cfg.boss_potion_adapter and final_pass:
            score = score + self._potion_adjustment(b, zc).to(score.dtype)
        logits = score.new_full((B, b["width"]), float("-inf")).index_put((b["cand_step"], b["cand_slot"]), score)
        # Rows without candidates (finished games) keep one placeholder to avoid an all -inf row
        logits = torch.where((~b["has_cand"])[:, None] & (torch.arange(logits.shape[1], device=e.device) == 0), 0.0, logits)
        return logits, fh

    def _value_in(self, b: dict, e: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Value head input [B, 2d]: global repr + privileged pooling."""
        d = e.shape[1]
        B = b["core_idx"].shape[0]
        vs = self.cfg.vocab_size
        # Value: global repr + privileged pooling of the draw-pile top (weighted by true position, top weighted most)
        top = e.new_zeros(B, d).index_add_(0, b["draw_step"], self._take(e, b["draw_tok"]) * b["draw_w"][:, None]) / b["draw_wsum"][:, None]
        priv = self.priv_proj(top)
        if b.get("priv_enc") is not None:      # format 11 privileged: pre-rolled encounters, roll simulation (value head only)
            pe = self.id_emb(b["priv_enc"].clamp(0, vs - 1)).reshape(-1, 2 * d)
            priv = priv.index_add(0, b["priv_enc_step"], self.priv_enc(pe).to(priv.dtype))
            pr = self.id_emb(self._take(b["tok_ints"][:, 1], b["roll_tok"]).clamp(0, vs - 1))
            priv = priv.index_add(0, b["roll_step"], self.priv_roll(pr).to(priv.dtype))
        if self.cfg.future_content and b.get("fut_tok") is not None and b["fut_tok"].numel():     # pre-generated run content (decision record 259)
            fid = self._take(b["tok_ints"][:, 1], b["fut_tok"]).clamp(0, vs - 1)
            h = F.gelu(self.fut_in(torch.cat([self.fut_emb(fid), self.fut_slot(b["fut_code"].clamp(0, FUT_CODES - 1))], -1)))
            pooled = h.new_zeros(B, h.shape[1]).index_add_(0, b["fut_step"], h * b["fut_w"][:, None].to(h.dtype))      # per-step average
            priv = priv + self.fut_out(pooled).to(priv.dtype)
        if self.cfg.oracle and b.get("orc_tok") is not None and b["orc_tok"].numel():       # oracle records (decision record 280)
            oid = self._take(b["tok_ints"][:, 1], b["orc_tok"]).clamp(0, vs - 1)
            h = F.gelu(self.orc_in(torch.cat([self.orc_emb(oid), self.orc_slot(b["orc_slot"].clamp(0, ORC_SLOTS - 1)),
                                              self.orc_sub(b["orc_sub"].clamp(0, ORC_SUBS - 1))], -1)))
            pooled = h.new_zeros(B, h.shape[1]).index_add_(0, b["orc_step"], h * b["orc_w"][:, None].to(h.dtype))
            priv = priv + self.orc_out(pooled).to(priv.dtype)
        return torch.cat([g, priv], -1)


POWER, CREATURE, RELIC, ORB, MOVE, SPHERE_CELL, ROUTE_SUMMARY, COMBAT_STAT, MAP_NODE = 3, 2, 5, 7, 10, 11, 14, 15, 8     # record kinds (sts2env.protocol.TokenKind)
MINIGAME_CELL, BUY = 18, 14      # candidate kinds (sts2env.protocol.ActionKind)
OPTION = 9              # record kind: option


def _split_v11(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split feature positions added since format 11 out of record features: returns (features with those positions zeroed, features with only those positions).
    New positions: power 2 (display value), move 14 (cards inserted), player creature 18, 19 (hand self-damage, extra block; creature feature 5 = is player), all combat-counter features;
    format 12 added move 15-17 (strength to self, to allies, block gained): feat_v11's columns there had no input and were always 0, so outputs unchanged at launch."""
    cols = torch.arange(tf.shape[1], device=tf.device)
    player = (kind == CREATURE) & (tf[:, 5] > 0)
    m = (((kind == POWER)[:, None] & (cols == 2)) | ((kind == MOVE)[:, None] & (cols >= 14) & (cols <= 17))
         | (player[:, None] & ((cols == 18) | (cols == 19))) | (kind == COMBAT_STAT)[:, None])
    return tf.masked_fill(m, 0.0), tf * m


def _split_v19(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature positions added in format 19: option record 8-11, 16-19 (the whole event's DynamicVars on event options, via feat_v19; 0 for other options)."""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (kind == OPTION)[:, None] & (((cols >= 8) & (cols <= 11)) | (cols >= 16))
    return tf.masked_fill(m, 0.0), tf * m


def _split_v18(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature positions added in format 18: map node 16-18 (real ? room odds, via map_v18). Reroll-pool record feature 18 is not split: the whole record is gated."""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (kind == MAP_NODE)[:, None] & (cols >= 16) & (cols <= 18)
    return tf.masked_fill(m, 0.0), tf * m


def _split_v17(tf: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
    """Feature positions added in format 17: power record 7 (order in the owner's power list, via pw_order). Return-to-hand record feature 19 is not split: the whole record is gated."""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (kind == POWER)[:, None] & (cols == 7)
    return tf.masked_fill(m, 0.0), tf * m


def _split_v16(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature positions added in format 16: option record 12-15 (12-14 via feat_v16; 15 is the traded-back relic's vocab ID, handled via gain_tok / gain_id, only removed from the original map here)."""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (kind == OPTION)[:, None] & (cols >= 12) & (cols <= 15)
    return tf.masked_fill(m, 0.0), tf * m


def _split_v15(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature positions added in format 15: orb 3 (passive triggers at end of turn), divination cell 16-19 (item size, cells left, item list), power 4-6 (power's own values, triggered this turn)."""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (((kind == ORB)[:, None] & (cols == 3)) | ((kind == SPHERE_CELL)[:, None] & (cols >= 16))
         | ((kind == POWER)[:, None] & (cols >= 4) & (cols <= 6)))
    return tf.masked_fill(m, 0.0), tf * m


def _split_v14(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature positions added in format 14: relic 3-7 (wax, disabled, active, triggered this fight, melt order), combat counter 19 (added self-damage from playing one more card)."""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = ((kind == RELIC)[:, None] & (cols >= 3) & (cols <= 7)) | ((kind == COMBAT_STAT)[:, None] & (cols == 19))
    return tf.masked_fill(m, 0.0), tf * m


def _split_v13(tf: torch.Tensor, kind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature positions added in format 13: combat counter 13-19, route summary 16-19, power record 3 (enchantment disabled, decision record 183) (previously 0). Returns (features with those zeroed, features with only those positions);
    the latter go through a separate feat_v13, not the original feat_v11 (its columns 14-19 were trained on move and player-creature features) or feat_x."""
    cols = torch.arange(tf.shape[1], device=tf.device)
    m = (((kind == COMBAT_STAT)[:, None] & (cols >= 13)) | ((kind == ROUTE_SUMMARY)[:, None] & (cols >= 16))
         | ((kind == POWER)[:, None] & (cols == 3)))
    return tf.masked_fill(m, 0.0), tf * m


def _split(
    f_combat: nn.Module, f_macro: nn.Module, x: torch.Tensor, macro: torch.Tensor,
    k: int = 0, *, rows: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Route rows to two heads: rows with macro true use the out-of-combat head, others the combat head. With k 0 the head outputs a scalar (returns [B]), otherwise k values (returns [B, k])."""
    if rows is None:
        m = macro.nonzero().squeeze(-1)
        c = (~macro).nonzero().squeeze(-1)
    else:
        c, m = rows
    yc, ym = f_combat(x[c]), f_macro(x[m])
    if not k:
        yc, ym = yc.squeeze(-1), ym.squeeze(-1)
    return yc.new_empty((x.shape[0], k) if k else x.shape[0]).index_put((c,), yc).index_put((m,), ym)


# New heads -> which head to copy from when an old checkpoint lacks them (None keeps random init)
_NEW_HEADS = {"rcy_": None, "feat_v29.": None, "cand_v29.": None, "phi_mlp.": None, "cand_mlp_m.": "cand_mlp.", "value_mlp_m.": "value_mlp.", "boss_emb.": None, "move_in.": None, "move_out.": None,
              "feat_x.": None, "cand_feat_x.": None, "content_proj.": None, "feat_c.": None, "pool_n": None,
              "priv_enc.": None, "priv_roll.": None, "feat_v11.": None,
              "feat_v13.": None, "bind_pw_in.": None, "bind_pw_out.": None, "bind_pool_in.": None, "bind_pool_out.": None,
              "boss2_emb.": None, "feat_v14.": None, "hist_lin.": None, "hist_n_emb.": None, "hist_e_emb.": None,
              "feat_v15.": None, "stage_lin.": None, "cand_feat_v15.": None,
              "enc_next.": None, "enc_bag.": None, "enc_seen.": None, "draw_lin.": None, "feat_v16.": None, "cand_feat_v16.": None, "gain_gate": None,
              "shop_lin.": None, "pw_order.": None, "ret_gate": None,
              "v18_lin.": None, "map_v18.": None, "bridge_gate": None,
              "cand_v19.": None, "v19_lin.": None, "shop_gate": None, "feat_v19.": None, "cand_v26.": None, "feat_v27.": None,
              "fut_emb.": None, "fut_slot.": None, "fut_in.": None, "fut_out.": None,
              "orc_emb.": None, "orc_slot.": None, "orc_sub.": None, "orc_in.": None, "orc_out.": None,
              "value_hl.": None, "value_hl_m.": None, "hl_beta": None, "value_aux.": None, "kind_x.": None,
              "fh_pred.": None, "fh_res.": None}


# Three embedding tables indexed by vocab ID; after a game update the vocab only grows, and new ID rows must be zeroed (see zero_new_vocab)
_VOCAB_TABLES = ("id_emb.weight", "aux_emb.weight", "cand_id_emb.weight", "fut_emb.weight", "orc_emb.weight")
UNK_ID = 1          # vocab <unk> (line 2 of vocab.txt; engine Vocab.Unknown)

# Keys (by prefix) that existed in the old game but were not in the vocab then (observed as <unk>). Later added to the vocab, they are new IDs for old checkpoints:
# on load these rows are not zeroed but take the <unk> row, so old models see bit-identical inputs; continued training then differentiates them.
# - Neow's 30 opening relic options (EVENTOPT:NEOW.pages.INITIAL.options.<relic>): v0.111.0 and earlier localization had no per-option keys, so always <unk> (the relic itself is in the extra ID);
#   in the v0.113.0 port Catalog.AllKeys lists them per Neow.cs RelicOption<T>, appended at the end of the vocab (ids 2,527-2,556)
WAS_UNK_PREFIXES = ("EVENTOPT:NEOW.pages.INITIAL.options.",)


def was_unk_ids(vocab: list[str] | None = None) -> list[int]:
    """IDs of vocab keys starting with WAS_UNK_PREFIXES; reads engine/catalog/vocab.txt if vocab is not given."""
    if vocab is None:
        from .catalog import Catalog
        vocab = Catalog().vocab
    return [i for i, k in enumerate(vocab) if k.startswith(WAS_UNK_PREFIXES)]


@torch.no_grad()
def zero_new_vocab(net: nn.Module | dict, lo: int, hi: int, was_unk: list[int] | None = None) -> int:
    """Vocab grew from entry lo to hi (game update): zero the embedding rows of new IDs (section 8 of the technical roadmap: "pad new inputs' weights with 0").
    These rows were never used, their gradients were always 0 and Adam never updated them, so they hold their random init; unzeroed, new content looks like noise to the network.
    After zeroing, new cards and relics are represented only by kind, zone and numeric features, and old content's outputs are unchanged.
    New IDs that existed before but were recorded as <unk> (was_unk, found from the vocab by WAS_UNK_PREFIXES if not given) take the <unk> row instead: old models saw <unk> there,
    so zeroing would change their input (2026-11-13, Neow's opening relic options). net may also be a state_dict-style dict (EMA weights). Returns the number of rows set to <unk>."""
    sd = net.state_dict() if isinstance(net, nn.Module) else net
    ids = [i for i in (was_unk_ids() if was_unk is None else was_unk) if lo <= i < hi]
    for k in _VOCAB_TABLES:
        if k in sd:         # fut_emb exists only when future_content is on
            sd[k][lo:hi] = 0
            if ids:
                sd[k][ids] = sd[k][UNK_ID].clone()
    return len(ids)


CO_BINS = 41        # bins for post-fight HP (fraction of max HP at fight start, 0-1)
CO_POT_SLOTS = 5    # potion outputs cover at most 5 potions in frame order


class CombatOutcomeHeads(nn.Module):
    """Sure-win outcome heads (reports/跳过稳赢战斗方案.md): from the trunk global repr g at a fight's first frame, predict
    the post-fight HP distribution if won (HL-Gauss, CO_BINS bins) and the probability each potion gets used. Not part of PolicyValueNet: own parameters and optimizer,
    reading detached copies of g and potion embeddings, so no gradient reaches the trunk and policy/value learning is unaffected. Same structure as the two heads of the frozen-trunk model in tools/combat_model.py,
    whose trained heads can be used as initialization (config.co_init)."""

    def __init__(self, d: int):
        super().__init__()
        self.hp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, CO_BINS))
        self.pot = nn.Sequential(nn.Linear(2 * d + CO_POT_SLOTS, 2 * d), nn.GELU(), nn.Linear(2 * d, 1))
        edges = torch.linspace(0.0, 1.0, CO_BINS + 1)
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", (edges[:-1] + edges[1:]) / 2, persistent=False)

    def forward(self, g: torch.Tensor, id_emb: nn.Embedding, pot_vid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """g: [B, d]; pot_vid: [B, CO_POT_SLOTS] potion vocab IDs (0 = none). Returns HP distribution logits [B, CO_BINS] and potion logits [B, CO_POT_SLOTS]."""
        g = g.detach().float()
        hl = self.hp(g)
        B = g.shape[0]
        pe = id_emb(pot_vid.clamp(min=0)).detach().float()                        # [B, S, d]
        slot = F.one_hot(torch.arange(CO_POT_SLOTS, device=g.device), CO_POT_SLOTS).float().expand(B, -1, -1)
        pl = self.pot(torch.cat([g[:, None, :].expand(-1, CO_POT_SLOTS, -1), pe, slot], -1)).squeeze(-1)
        return hl, pl


def held_potion_ids(o) -> np.ndarray:
    """Our potions in the frame (vocab IDs), in frame order, padded with 0 to CO_POT_SLOTS."""
    ti = o.tok_ints
    v = ti[(ti[:, 0] == TokenKind.POTION) & (ti[:, 2] == Zone.ALLY), 1][:CO_POT_SLOTS]
    out = np.zeros(CO_POT_SLOTS, np.int64)
    out[:len(v)] = v
    return out


_REMAP_SEEN: set = set()


def checkpoint_content_names(net: nn.Module, w, content_names=None) -> tuple[str, ...] | None:
    """Feature names of content_proj's columns in a checkpoint: use the saved ones if present; if absent and the column count differs from now, recompute from the legacy catalog by count
    (content.legacy_content_names); if absent with the same count, assume the same feature set (trained on the same catalog) and return None meaning no alignment needed."""
    new = getattr(net, "content_names", None)
    if new is None or w is None:
        return None
    if content_names is not None:
        return tuple(content_names)
    if w.shape[1] == len(new):
        return None
    cfg = getattr(net, "cfg", None)
    return legacy_content_names(w.shape[1], cfg.vocab_size, cfg.content_enchant, cfg.content_upgrade) if cfg is not None else None


def load_state(net: nn.Module, state: dict, content_names=None) -> None:
    """Load weights; only heads added later (_NEW_HEADS) may be missing, with out-of-combat heads copied from combat heads; everything else must match one to one.
    content_names: the checkpoint's content-prior feature names (checkpoint content_names); used to align content_proj columns by name across game versions, inferred from column count if not given."""
    state = dict(state)
    w, cur = state.get("content_proj.weight"), net.state_dict().get("content_proj.weight")
    old_names = checkpoint_content_names(net, w, content_names)
    if old_names is not None and w is not None and cur is not None and w.shape[0] == cur.shape[0] and old_names != net.content_names:
        # Content catalog (game version) changed: move columns to their new positions by feature name, new features 0 (added in the v0.113.0 upgrade; the old way padded zeros at the end and misaligned columns)
        state["content_proj.weight"], hit = remap_columns(w, old_names, net.content_names)
        key = (len(old_names), len(net.content_names))
        if key not in _REMAP_SEEN:
            _REMAP_SEEN.add(key)
            print(f"content priors aligned by feature name: {len(old_names)} -> {len(net.content_names)} columns, {hit} matched, {len(net.content_names) - hit} new features zero-filled, "
                  f"{len(old_names) - hit} old-only columns dropped", flush=True)
    # Content priors gained appended feature columns (enchantment effects, decision record 180): old checkpoints' maps have fewer columns, new ones zero-filled, outputs unchanged at launch
    # (fallback when old feature names can't be inferred; when they can, columns were already aligned by name above and counts match)
    elif w is not None and cur is not None and w.shape[1] < cur.shape[1] and w.shape[0] == cur.shape[0]:
        if w.shape[1] != cur.shape[1]:
            print(f"warning: content priors {w.shape[1]} -> {cur.shape[1]} columns, could not infer the checkpoint's feature names; zero-padding at the end the old way (columns may be misaligned)", flush=True)
        state["content_proj.weight"] = torch.cat([w, w.new_zeros(w.shape[0], cur.shape[1] - w.shape[1])], 1)
    # The reverse (disabling later-appended columns such as content_upgrade): new columns are always last, so just truncate
    elif w is not None and cur is not None and w.shape[1] > cur.shape[1] and w.shape[0] == cur.shape[0]:
        state["content_proj.weight"] = w[:, :cur.shape[1]]
    # Loading a checkpoint trained with pre-generated run content (decision record 259) after turning it off: these layers only feed the value head; drop them when absent from the network, load the rest normally
    if not any(k.startswith("fut_") for k in net.state_dict()):
        state = {k: v for k, v in state.items() if not k.startswith("fut_")}
    if not any(k.startswith("orc_") for k in net.state_dict()):      # oracle records (decision record 280): same
        state = {k: v for k, v in state.items() if not k.startswith("orc_")}
    if not any(k.startswith("fh_") for k in net.state_dict()) and any(k.startswith("fh_") for k in state):
        # Candidate future readout head (Fool decision record 25) turned off: drop the checkpoint's readout head (its residual on combat candidate scores goes too, so policy outputs change slightly)
        state = {k: v for k, v in state.items() if not k.startswith("fh_")}
        print("loading weights: network has no candidate future readout head; dropping fh_pred / fh_res from the checkpoint (removing the residual)", flush=True)
    # Categorical value head, combat auxiliary heads (decision record 261): when turned off, drop them from checkpoints trained with them (if hl_beta had risen, the value reverts to the scalar head's);
    # when first turned on, old checkpoints lack the categorical head: hidden layers copied from the scalar value head, output layer kept zero
    own = net.state_dict()
    if not any(k.startswith("boss_potion.") for k in state):
        state.update({k: v for k, v in own.items() if k.startswith("boss_potion.")})
    for pre in ("value_hl.", "value_hl_m.", "hl_beta", "value_aux.", "kind_x."):
        if not any(k.startswith(pre) for k in own):
            state = {k: v for k, v in state.items() if not k.startswith(pre)}
    for dst, src in (("value_hl.", "value_mlp."), ("value_hl_m.", "value_mlp_m.")):
        if any(k.startswith(dst) for k in own) and not any(k.startswith(dst) for k in state):
            state.update({dst + "0." + k[len(src) + 2:]: v.clone() for k, v in list(state.items()) if k.startswith(src + "0.")})
    for new, src in _NEW_HEADS.items():
        if src and not any(k.startswith(new) for k in state):
            state.update({new + k[len(src):]: v for k, v in list(state.items()) if k.startswith(src)})
    missing, unexpected = net.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith(tuple(_NEW_HEADS)) for k in missing):
        raise RuntimeError(f"Checkpoint weights do not match the model: missing {missing}, unexpected {unexpected}")


def use_tf32() -> None:
    """Use TF32 for matmuls on Ampere+ GPUs: measured ~11% faster training with ~1e-3 relative error, negligible for PPO probability ratios.
    The learner also uses bf16 autocast (config.learner_bf16); actor inference stays FP32."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def masked_categorical(logits: torch.Tensor) -> torch.distributions.Categorical:
    return torch.distributions.Categorical(logits=logits)
