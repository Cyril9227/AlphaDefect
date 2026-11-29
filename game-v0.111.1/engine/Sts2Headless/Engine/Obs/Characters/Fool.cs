using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

// Fool（游戏 v0.113.0 的第六个角色）专属的观测：格式 24（Obs/Format.cs）。机制依据见适配报告与 fool_analysis（新版反编译源码）：
// - 箭矢：玩家战斗状态里的箭位（PlayerCombatState.Arrows，每支只差状态 Retrieved / Away / Destroyed），射击牌（标签 Shoot）射出最后一支可用的箭，
//   先结算这张牌的伤害再让目标获得扎穿（ImpaledPower：扎着的箭、HitCounter 初值 3）；之后对它每打中一段有力攻击 HitCounter − 1，到 0 拔出最早的一支、
//   重置为 3；目标死亡或逃跑时箭全部回来。没有可用的箭时射击牌照样打出、花能量，但攻击不执行（ArrowCmd.ShootArrowAtTarget）。
// - 旋律：本回合打出过带哇 / 啾 / 叽（CardTag.Wah / Cho / Ki）标签的牌，没有专门字段，按战斗历史现算（MelodyCmd）。
// - 悲伤：大量 Fool 牌往牌堆里塞悲伤（Sadness），苦恼（Anguish）按“本场你生成的悲伤张数”加伤（CardGeneratedEntry）。
//
// 本地移植（game-v0.111.1，游戏 v0.111.1）：v0.111 没有 Fool、箭矢、扎穿、旋律、悲伤这些内容（类型都不存在），它们在 v0.111.1 上不可能出现。
// 这里保留各函数的签名，把只对这些内容起作用的分支换成内容不存在时 v0.113.1 引擎的结果（箭位为空、没有射击牌、本回合没打过旋律牌、各能力层数为 0），
// 与 Fool 无关的部分（亡者之门的多次格挡、怨恨、拇指夹的段数、自动打出的牌、瞄准重放）照原样保留。
public sealed partial class Observation
{
    /// <summary>扎穿每拔出一支箭要打的段数（ImpaledPower 拔出后把 HitCounter 重置为 3）。</summary>
    const int ImpaleHits = 3;

    /// <summary>
    /// 格式 24：玩家的 Fool 战斗计数（战斗计数记录，特征 0 子类型为 4，所属记录为玩家），玩家看得到或数得出来：
    /// 1 箭位总数（含已摧毁），2 可用的箭，3 扎在敌人身上的箭，4 已摧毁的箭，5 本回合射出的箭，6 本场射出的箭，
    /// 7–9 本回合哇、啾、叽是否已激活（0/1），10 旋律种类数（0–3），11 本回合打出的旋律牌张数，12 本场你生成的悲伤张数（苦恼的口径）。
    /// 其他角色因为拿到射击牌而有箭位时同样适用，但只有格式 24（Fool）输出。
    /// </summary>
    void AddFoolStats(ICombatState cs, Player me, int playerTok)
    {
        try
        {
            // 本地移植（v0.111.1）：没有箭位（PlayerCombatState.Arrows）、射箭记录、悲伤与旋律，1–12 恒为 0；记录照旧输出（同 v0.113.1 引擎对非 Fool 角色）
            Begin(); _f[0] = 4;
            _ = me.PlayerCombatState!.Hand;      // v0.113.1 这里取 pcs.Arrows：没有战斗状态时抛异常、不输出这条记录，口径照旧
            Emit(null, TokenKind.CombatStat, 0, Zone.Ally, playerTok, 0);
        }
        catch { }
    }

    // 本地移植（v0.111.1）：扎穿（ImpaledPower）与钉住（Nail）不存在，ImpaledInfo、NailHits 删去（调用处一并删去）。

    /// <summary>射击牌（标签 Shoot）且打出的人现在没有可用的箭：攻击不会执行。本地移植（v0.111.1）：没有 Shoot 标签，恒为 false。</summary>
    static bool ShootDisabled(CardModel c) => false;

    // ------------------------------------------------------------------ 格式 25（Fool 第二版，游戏更新v0.113.0/观测独立核查.md）

    /// <summary>本地移植（v0.111.1）：没有 Shoot 标签（v0.113 的 Fool 内容），恒为 false。</summary>
    static bool IsShoot(CardModel c) => false;

    /// <summary>出牌时对自己造成的 HpLoss（倒吊人等：CreatureCmd.Damage 自己，Unblockable | Unpowered | Move），经掉血钩子，截掉小数。同 Ironclad 的 SelfHpLoss。</summary>
    static float CardSelfHpLoss(Player me, CardModel card)
    {
        try
        {
            var cs = me.Creature.CombatState!;
            var props = MegaCrit.Sts2.Core.ValueProps.ValueProp.Unblockable | MegaCrit.Sts2.Core.ValueProps.ValueProp.Unpowered | MegaCrit.Sts2.Core.ValueProps.ValueProp.Move;
            decimal d = card.DynamicVars.HpLoss.BaseValue;
            d = MegaCrit.Sts2.Core.Hooks.Hook.ModifyHpLost(cs.RunState, cs, me.Creature, d, props, me.Creature, card, MegaCrit.Sts2.Core.Hooks.HpLossHookPhase.All, out _);
            return MathF.Floor((float)d);
        }
        catch { return 0; }
    }

    /// <summary>这个生物本回合受到过没被挡住的伤害（怨恨的段数条件，同 Spite.LostHpThisTurn）。</summary>
    static bool LostHpThisTurn(Creature c)
    {
        try { return CombatManager.Instance.History.Entries.OfType<MegaCrit.Sts2.Core.Combat.History.Entries.DamageReceivedEntry>().Any(e => e.HappenedThisTurn(c.CombatState!) && e.Receiver == c && e.Result.UnblockedDamage > 0); }
        catch { return true; }
    }

    /// <summary>出牌时攻击段数经 Hook.ModifyAttackHitCount 修正（拇指夹：多段攻击 +1 段；与 XHits 的 H 同一写法）。</summary>
    static float ModHits(CardModel c, int h)
    {
        try { return c.CombatState is { } cs ? (float)MegaCrit.Sts2.Core.Hooks.Hook.ModifyAttackHitCount(cs, MegaCrit.Sts2.Core.Commands.DamageCmd.Attack(0m).FromCard(c, null), h) : h; }
        catch { return h; }
    }

    /// <summary>v0.113.0 修正（F113）：这张牌每次打出实际获得几次卡面格挡。啾 四肢固定两次（ChoLimbs.OnPlay 循环两次 GainBlock）；
    /// 啾 坚定有可用的箭时两次（ChoFirm.OnPlay：ArrowCmd.PlayerHasAnyArrows 则多一次）；其余一次。拉伸按每次获得格挡各加一次，卡面预览的格挡已含它。</summary>
    static int BlockGains(CardModel c)
    {
        try
        {
            return c switch
            {
                // 本地移植（v0.111.1）：啾 四肢、啾 坚定（Fool 的牌）不存在，两个分支删去
                // 亡者之门（亡灵契约师）：本回合你施加过灾厄时多 Repeat（2）次（DeathsDoor.OnPlay，WasDoomAppliedThisTurn：本回合、施加者为你的 PowerReceivedEntry）
                MegaCrit.Sts2.Core.Models.Cards.DeathsDoor when c.Owner?.Creature is { } oc && oc.CombatState is { } ocs
                    && CombatManager.Instance.History.Entries.OfType<MegaCrit.Sts2.Core.Combat.History.Entries.PowerReceivedEntry>()
                        .Any(e => e.HappenedThisTurn(ocs) && e.Power is MegaCrit.Sts2.Core.Models.Powers.DoomPower && e.Applier == oc) => 1 + c.DynamicVars.Repeat.IntValue,
                _ => 1,
            };
        }
        catch { return 1; }
    }

    /// <summary>v0.113.0 修正（F113）：这张牌每次打出给你生成几张悲伤（万事无忧按张数给格挡；AllIsWellPower.AfterCardGeneratedForCombat，生成者为你）。
    /// 说笑、哀伤打击按 Cards，翻找、刻薄 1 张，活跃气氛按 "Sadness"；悲痛一击是最后一次打出后整张变成悲伤（按张算一次，调用处处理）。</summary>
    static int SadnessMade(CardModel c)
    {
        // 本地移植（v0.111.1）：说笑、哀伤打击、翻找、刻薄、活跃气氛（Fool 的牌）都不存在，恒为 0
        return 0;
    }

    /// <summary>一段伤害只过伤害上限钩子（ModifyDamageHookType.Cap，散雨射击的溅射这样打），截掉小数。只读。</summary>
    static float CapDmg(ICombatState cs, Creature target, Creature? dealer, decimal amount, MegaCrit.Sts2.Core.ValueProps.ValueProp props, CardModel? card)
    {
        try { return MathF.Floor((float)MegaCrit.Sts2.Core.Hooks.Hook.ModifyDamage(cs.RunState, cs, target, dealer, amount, props, card, null, MegaCrit.Sts2.Core.Hooks.ModifyDamageHookType.Cap, CardPreviewMode.None, out _)); }
        catch { return MathF.Floor((float)amount); }
    }

    /// <summary>
    /// v0.113.0 修正（F113）：出牌候选 4–7 补上 Fool 的附带伤害、斩杀，另返回附带格挡（算进候选 8）。照游戏的结算顺序逐次打出（每次打出先 OnPlay，再 AfterCardPlayed）：
    ///   这张牌自己的伤害：有目标、打全体、只剩一个敌人的打随机，各按界面预览的单次伤害与段数（同 SilentPreview 的口径）。
    ///     射击牌（标签 Shoot）打出多次（叽 诗句等）时，只有前“可用箭数”次射出箭、造成伤害（ArrowCmd.ShootArrowAtTarget 没箭时整个攻击不执行；中途拔回的箭不算，偏保守）。
    ///   射出箭时（扎穿，ArrowCmd.ImpaleTarget：先结算伤害、再扎穿）：
    ///     爆炸箭矢：每次扎穿对所有可攻击的敌人造成层数点 Unpowered 伤害（ExplosiveArrowsPower.AfterArrowImpaled；目标这一箭死了也照样触发）；
    ///     散雨射击：把对目标造成的伤害（含溢出，即对目标的预览伤害）以 Move、只过伤害上限钩子的方式打其余可攻击的敌人（RainShot.OnPlay）。
    ///   大树将倾：这一击打死目标时，对其余敌人各打 OnKillDamage（按对它的界面预览）。审判：目标当前生命 ≤ 阈值时直接斩杀（候选 7 为 1）。
    ///   附带效果（AfterCardPlayed）：暴力和弦：本回合第一张哇（MelodyCmd.IsFirstPlayThisTurn）对所有可攻击的敌人造成层数点 Unpowered 伤害，只在第一次打出时。
    ///   附带格挡：歌之道（本回合第一张啾，层数点）、摇篮曲（这一张打完本回合三种旋律都有、本回合还没触发，层数点）、万事无忧（每生成一张悲伤，层数点）、
    ///     合股线（每拔出一支你的箭 4 点：对被你扎穿的目标打满 HitCounter 段有力攻击拔出一支，目标被打死时扎着的箭全部拔出；召回、连根拔起、拧下拔光），
    ///     都是 Unpowered（不吃敏捷、拉伸），经 Hook.ModifyBlock（同余像）。
    /// 4–7 的口径同 SilentPreview：有目标时 4 单次伤害、5 每次打出的段数、6 对目标的总伤害（自己的加上落在目标上的附带伤害，不扣格挡）、7 能不能打死目标；
    /// 打全体时 6 为各敌人之和、7 为打死几个。附带伤害打死的其他敌人也记进 killed（候选 10 不算它们的攻击）。有附带伤害时按这里的口径重算（不再含格式 21 的紧勒、群蛇形态），
    /// 没有时 4–7 原样返回。第五轮（F113）：重放时瞄准、寂灭只算第一次（PdNoAim）；自动打出的牌（AutoPlays）的伤害、格挡算进来，
    /// 能量与进手记在 _autoGain、离手的牌记在 _autoHand / _autoGone（候选 10、12、13 用）。只读。
    /// </summary>
    (float c4, float c5, float c6, float c7, List<Creature>? killed, float block) FoolPreview(CardModel card, Creature? tgt, Player me,
        float c4, float c5, float c6, float c7, List<Creature>? killed, Dictionary<Creature, float>? hpOut)
    {
        float block = 0;
        try
        {
            var cs = me.Creature.CombatState!;
            _ = me.PlayerCombatState!.Hand;      // v0.113.1 这里取 pcs.AvailableArrowCount：没有战斗状态时抛异常、原样返回，口径照旧
            var foes = cs.Creatures.Where(c => !c.IsPlayer && c.Side != me.Creature.Side && c.IsAlive).ToList();
            var hittable = foes.Where(c => Hittable(cs).Contains(c)).ToList();
            var unpowered = MegaCrit.Sts2.Core.ValueProps.ValueProp.Unpowered;
            var move = MegaCrit.Sts2.Core.ValueProps.ValueProp.Move;
            int plays = PlayCount(card, tgt);
            bool shoot = IsShoot(card);     // 本地移植（v0.111.1）：恒为 false
            int avail = 0;                  // 本地移植（v0.111.1）：没有箭位（shoot 为 false 时不用）

            // 附带格挡（与伤害无关的几项）
            // 本地移植（v0.111.1）：歌之道、摇篮曲、万事无忧（Fool 的能力）不存在，旋律标签也不存在，这三项附带格挡恒为 0，删去

            // 自己的伤害（逐敌人的界面预览）
            List<Creature>? hitList = tgt != null ? new List<Creature> { tgt } : card.TargetType switch
            {
                TargetType.AllEnemies => foes.Where(c => IsHittableM(c)).ToList(),
                TargetType.RandomEnemy when foes.Count == 1 && IsHittableM(foes[0]) => foes,
                _ => null,
            };
            var per = new Dictionary<Creature, (float pd, int hits)>();
            var perX = new Dictionary<Creature, float>();      // 第五轮：重放时的单段伤害（瞄准、寂灭只加在第一次箭攻击上，见 PdNoAim）
            foreach (var f in hitList ?? new List<Creature>())
            {
                var (pd, _, h) = Preview(card, f);
                if (pd < 0) { per.Clear(); perX.Clear(); break; }
                per[f] = (pd, (int)h);
                perX[f] = plays > 1 ? PdNoAim(card, f, pd) : pd;
            }
            Preview(card, null);
            int shots = shoot ? Math.Min(plays, avail) : 0;
            if (shoot && per.Count > 0 && per.Values.All(v => v.hits == 0)) shots = 0;      // 重复射击 X 为 0：整张牌不执行，不射箭
            // 本地移植（v0.111.1）：爆炸箭矢、暴力和弦（能力）、散雨射击、大树将倾、审判（牌）、合股线（遗物）都是 v0.113 的 Fool 内容，不存在：
            // 层数为 0、判断为 false，审判的斩杀分支与合股线的拔箭格挡删去
            int explo = 0;
            int chord = 0;
            bool rain = false;
            bool timber = false;

            // 第五轮：这张牌自动打出的牌（啾 副歌、塔罗“愚者”“恶魔”、失落鲁特琴，见 AutoPlays），它们的伤害、格挡、能量与进手算进这一步
            var (apList, apHand, apGone) = AutoPlays(card, me);
            // 格式 29（G02）：Riders29 先记下的整手消耗、浩劫顶牌的能量与进手在这里累加、合并，不再覆盖
            if (V29)
            {
                _autoHand += apHand;
                if (apGone != null) _autoGone = _autoGone == null ? apGone : _autoGone.Concat(apGone.Where(g => !_autoGone.Contains(g))).ToList();
            }
            else { _autoHand = apHand; _autoGone = apGone; }
            var ap = apList.Count > 0 ? AutoPlayEffect(apList, me) : default;
            if (apList.Count > 0) { block += ap.block; _autoGain = V29 ? (_autoGain.energy + ap.energy, _autoGain.cards + ap.cards) : (ap.energy, ap.cards); }
            bool aimReplay = plays > 1 && per.Any(kv => perX[kv.Key] < kv.Value.pd);
            bool dmgRiders = (shots > 0 && (explo > 0 || rain || shots < plays)) || chord > 0 || timber
                || aimReplay || (apList.Count > 0 && (ap.sure.Values.Any(l => l.Count > 0) || ap.exp.Values.Any(v => v > 0)));
            bool tgtDead = tgt != null && c7 > 0;
            if (dmgRiders)
            {
                var seq = foes.ToDictionary(f => f, _ => new List<Hit>());
                var own = foes.ToDictionary(f => f, _ => 0f);
                var extra = foes.ToDictionary(f => f, _ => 0f);
                float ownMax = 0; int ownHits = 0;
                void Add(Creature f, Hit h, bool isOwn)
                {
                    if (!seq.ContainsKey(f)) return;
                    seq[f].Add(h);
                    if (isOwn) { own[f] += h.Dmg; ownMax = Math.Max(ownMax, h.Dmg); } else extra[f] += h.Dmg;
                }
                bool Dead(Creature f) => seq[f].Count > 0 && SeqHpLoss(f, seq[f]) >= f.CurrentHp;
                foreach (var (_, v) in per) ownHits = Math.Max(ownHits, v.hits);
                for (int r = 0; r < plays; r++)
                {
                    bool armed = !shoot || r < shots;
                    if (armed)
                        foreach (var (f, v) in per)
                            for (int i = 0; i < v.hits; i++) Add(f, new Hit(r == 0 ? v.pd : perX[f], true, move, me.Creature, card), true);
                    if (shoot && armed && tgt != null)
                    {
                        if (rain && per.TryGetValue(tgt, out var tv))
                            foreach (var o in hittable)
                                if (!ReferenceEquals(o, tgt)) Add(o, new Hit(CapDmg(cs, o, me.Creature, (decimal)tv.pd, move, card), true, move, me.Creature, card), false);
                        if (explo > 0)
                            foreach (var f in hittable)
                                if (!(ReferenceEquals(f, tgt) && Dead(f))) Add(f, new Hit(HitDmg(cs, f, me.Creature, explo, unpowered, null), true, unpowered, me.Creature, null), false);
                    }
                    if (timber && armed && Dead(tgt!))
                    {
                        foreach (var o in hittable)
                        {
                            if (ReferenceEquals(o, tgt) || Dead(o)) continue;
                            Preview(card, o);
                            if (card.DynamicVars.TryGetValue("OnKillDamage", out var ok)) Add(o, new Hit(MathF.Floor((float)ok.PreviewValue), true, move, me.Creature, card), false);
                        }
                        Preview(card, null);
                    }
                    if (r == 0 && chord > 0)
                        foreach (var f in hittable) Add(f, new Hit(HitDmg(cs, f, me.Creature, chord, unpowered, null), true, unpowered, me.Creature, null), false);
                }
                // 自动打出的牌：确定的逐段记进去，按期望摊的只进 6
                if (apList.Count > 0)
                    foreach (var f in foes)
                    {
                        if (ap.sure.TryGetValue(f, out var hs)) foreach (var h in hs) if (!Dead(f)) Add(f, h, false);
                        if (ap.exp.TryGetValue(f, out var ev)) extra[f] += ev;
                    }
                var dead = foes.Where(Dead).ToList();
                if (hpOut != null) foreach (var f in foes) if (seq[f].Count > 0) hpOut[f] = SeqHpLoss(f, seq[f]);
                if (tgt != null)
                {
                    if (per.TryGetValue(tgt, out var tv2)) c4 = tv2.pd;
                    c5 = ownHits; c6 = own[tgt] + extra[tgt]; c7 = dead.Contains(tgt) ? 1 : 0;
                    tgtDead = c7 > 0;
                }
                else
                {
                    c4 = ownMax > 0 ? ownMax : foes.Select(f => seq[f].Select(h => h.Dmg).DefaultIfEmpty(0).Max()).DefaultIfEmpty(0).Max();
                    c5 = ownHits; c6 = foes.Sum(f => own[f] + extra[f]); c7 = dead.Count;
                }
                killed = dead.Count > 0 ? dead : null;
            }
        }
        catch { }
        return (c4, c5, c6, c7, killed, block);
    }

    /// <summary>
    /// v0.113.0 修正（F113）：傻瓜（SimpletonPower）在回合末的自动出牌阶段（AfterAutoPostPlayPhaseEntered，回合结束效果之前）打出几张牌：每层一次，
    /// 从手里不带“不能打出”的牌里取费用最低的一组（X 费排最后），并列时按随机数挑一张、自动打出（不花能量，无目标的按随机目标）。
    /// 这里只在最低费用的那组只有一张、或几张完全相同（同一张牌、同升级、同附魔）时才算是确定的；遇到真随机就停（后面的也不算）。
    /// 第五轮（F113）：相同改用 SameCard（附魔层数、苦痛也要一样）；剩下的次数不少于这一组的张数时整组都会打出（顺序随机，但打出哪些是确定的），也算进来。只读。
    /// </summary>
    // 本地移植（v0.111.1）：傻瓜（SimpletonPower）不存在，SimpletonPlays 删去（调用处一并删去）。

    /// <summary>v0.113.0 修正（F113）：玩家活着的瓦皮（我方宠物，挂着 WuppysLoyaltyPower：格挡之前替主人挨有力攻击，CreatureCmd.Damage 的 ModifyPreBlockDamageTarget）。
    /// 本地移植（v0.111.1）：瓦皮与 WuppysLoyaltyPower 不存在，恒为 null。</summary>
    static Creature? WuppyOf(ICombatState cs, Player me) => null;
}
