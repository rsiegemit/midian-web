# Errata and changes

The current state of every correction that affects a reported number or how the stored rows are read. The full, dated
record (errata 1-30, every number that moved, the pre-registration verdicts) is
[archive/CHANGES_AND_ERRATA.md](archive/CHANGES_AND_ERRATA.md); every departure from the original specification is in
[archive/DEVIATIONS.md](archive/DEVIATIONS.md).

## Errata 25-44

| # | date | what was wrong | fix | effect on the paper's numbers |
|---|---|---|---|---|
| 25 | 2026-09-14 | The framework shortlist was clone-filled. Agents that share a prompt signature share a memoised self-description and memoised answers, so a stable TF-IDF top-10 fills with copies of one agent once a population has more copies than slots (every top-10 on the bimodal and heavy-tail populations; one signature at n = 10<sup>5</sup> specialist). | Labeled variant `dedup: true` (one agent per distinct description), run in separate `_dd` grids; later the dense, BM25, fusion and reranker shortlists. | Pre-registered rows unchanged and reported as such; the figures show each shortlist source separately (Figures E-H). |
| 26 | 2026-09-14 | The plain `sequential_halving` arm is scored by a trusted observer the setting never provides. | Withdrawn from every table and figure; only the peer-reported halving is a rival. | None drawn; its rows stay in the raw grids. |
| 27 | 2026-09-19 | The lie inflates the declared matrix but not the self-description text, so every text shortlist is identical across liar regimes. | Stated beside every cross-regime claim about a text shortlist; a partial lying-text condition (`lie_text`) was run separately. | Text-shortlist arms look liar-robust by construction; the declared-channel arms are the ones the lie attacks. |
| 28 | 2026-09-22 | Damaged framework environments made workers fail on some nodes; the adapter fell back to declared argmax and wrote rows that measured declared argmax under a framework's name (4,269 rows, mostly CrewAI and ADK). | Environments restored byte-identically; infrastructure errors now fail the unit; contaminated rows quarantined and rerun. | Only lowers framework numbers (the contamination had biased CrewAI and ADK upward). |
| 29 | 2026-09-23 | A supervisor's own invalid action (a tool that does not exist, a non-candidate name) was counted as an infrastructure error and failed units. Separately, RouterEval's MMLU family order depended on the hash seed (two subjects tie). | Invalid actions are non-picks (declared argmax inside the shortlist, 0 under `success_strict`, counted as `invalid_action`); ties broken by name. | Failed units rerun; RouterEval means unaffected. |
| 30 | 2026-09-23 | Three leaks on the non-live backends: declarations were a near-exact answer key (corr(S, D) 0.99 against 0.36 live); replay probed and routed on the same prompts; RouterEval / LLMRouterBench streams repeated test prompts. Also: RouterEval pools are stored weak to strong, so lowest-index tie-breaks favoured weak agents; and one probe call gave a repeated (agent, family) the same instance (affects only `trueskill_per_family`). | Opt-in cell values `declared_source: calibrated`, replay `split: true`, `no_repeat: true`, `shuffle: true`; the probe index fixed (changes default TrueSkill rows only). New `*_cal` / `*_norep_cal` grids. | Figure B's four non-live families and Figure H read only the new grids; declared argmax fell from 0.96-1.00 of oracle to 0.38-0.74. Live numbers unchanged. TrueSkill rows predating the fix are not read. |
| 31 | 2026-09-25 | More supervisor behaviours failed framework units as infrastructure errors: MAF's orchestrator naming "None" as the next speaker (2026-09-27, the max-lie TF-IDF grid; the non-candidate case of erratum 29), LlamaIndex's selector returned JSON without its `choice` field, and Magentic-One's own orchestrator prompt outgrew the supervisor's 8,192-token context (deterministic). Separately, the n = 10<sup>2</sup> reference lines of the shortlist figures still pooled the pre-09-02 probe instances of `live_core_n100`, which the bars had dropped; and the runner re-read `rows.csv` with pandas' inexact float parser, so CSV-only rows drifted a few ulps per merge. | Both behaviours are invalid actions (non-picks, as in erratum 29); `live_core_n100` left out of the reference lines too; `rows.csv` read with `float_precision="round_trip"`. | Failed units rerun (four-arm ablation, text lie at 10<sup>5</sup>); n = 10<sup>2</sup> oracle / random / MIDIAN lines of Figure E recomputed from the current-instance grids; no stored value moves beyond the last-ulp drift already present. |
| 32 | 2026-10-09 | When MIDIAN's online audit excluded a reporter, it re-aggregated that cohort from the level-0 reports alone, discarding the verification and online evidence, and could re-pick unverified members (partial liars among them) over verified winners; found after the runs. Only cells with liars (beta > 0) have exclusions; beta = 0 rows are exact. | Labelled variant `midian{reagg: keep}` (commit 1663638), rerun on every beta > 0 MIDIAN cell a figure draws: the 41 `<source>_fix` grids of `configs/grids/midian_fix.yaml`. | Only the 10-seed `*_new` build (`RTE_SEEDS_4_10=1`) changes: it draws the fixed rows as MIDIAN in place of `midian{}` in every beta > 0 cell (`rows.swap_fixed`). The original figures and their numbers are unchanged and still show `midian{}`. |
| 33 | 2026-11-10 | Under churn (agents replaced in place, ids reused), MIDIAN with audits left an arrival the id's audit strikes and exclusion and every stored report by or about the id's former holder: a newcomer could start excluded as a reporter, and a later online exclusion re-aggregated its cohort from the former holder's reports. The repair estimate also ignored the exclusion mask the build applies. Flagged in the FAS hand-off review, after the runs. Only cells with liars (beta > 0) have strikes; beta = 0 rows are exact. | Labelled variant `midian{rejoin: fresh}`, POST-HOC; grid `churn_n1000_rejoin` runs churn_n1000's two audited MIDIAN arms with both fixes (`reagg: keep, rejoin: fresh`) on its beta = 0.25 cells. `churn_n1000_fw_dd` is unaffected (frameworks never call MIDIAN's churn). | Stored `churn_n1000` rows and the numbers read from them are unchanged (default `rejoin: inherit`). On the Bernoulli backend at churn_n1000's cells (5 seeds) the fix moves MIDIAN by -0.000 to +0.032 at beta = 0.25 (most at 30 % churn), both fixes together +0.007 to +0.044; nothing moves at beta = 0. The live rerun's numbers will be reported against the stored ones. |
| 34 | 2026-11-10 | Figure I (max lie): the best framework's standard-lie tick was meant to be the declared top-k pair, as its max-lie bar, but the filter looked for `fw_` names in the shortlist CSV, which names frameworks by abbreviation, so it never matched and the tick kept Figure A's best framework over every shortlist source. That overstated how much the maximal lie costs the frameworks. Found in review, after the figures were drawn. | The filter matches the abbreviations (`lie_max_fig.py`, commit after 52cd5dc); I_max_lie and I_max_lie_new rebuilt. | Only the three best-framework standard-lie ticks move, in both figures: n = 10<sup>3</sup> 0.560 -> 0.551, 10<sup>4</sup> 0.623 -> 0.554, 10<sup>5</sup> 0.609 -> 0.570 (the drop to the max-lie bar at 10<sup>4</sup> shrinks from 0.136 to 0.067). Every bar and the oracle line are unchanged. |
| 35 | 2026-11-11 | LlamaIndex's selector also fails to parse a `choice` that is prose ("Choice 10 mentions 'gcd' ...", `int()` raises) or null (`None - 1` raises): the same supervisor behaviour as erratum 31's missing field, but these two messages were still counted as infrastructure errors, so three de-cloned cells (`fw_declone_n1000` heavy-tail beta 0 / 0.5 seed 3, `fw_declone_n10k` bimodal beta 0 seed 1; 4 of 99-187 calls each) wrote no row, again on retry (temperature 0). Found in the runs; POST-HOC. | Both messages are invalid actions (non-picks, as in erratum 29); the three cells rerun. | Stored rows are not recomputed. The infrastructure path retried a failing call once before the same declared-argmax fallback; the invalid-action path does not retry. At temperature 0 the retries failed alike (the two n = 10<sup>3</sup> cells refused again with the same 4 calls), so the picks match; those calls now count as `invalid_action`, not `infra_errors`. |
| 36 | 2026-11-11 | MIDIAN's churn repair undid its own verification. It re-picked all K families of an arrival's leaf from the current estimates, in which verification had shrunk the verified holders but not their cohort-mates' level-0 estimates, so unverified mates displaced verified holders (59 % of leaf holders are not their leaf's argmax after the build). Found in a code audit, after the runs; it understates MIDIAN under churn. | Labelled variant `midian{repair: verify}`, POST-HOC, code only: it re-picks only the families the arrival held or now beats and verifies a pick before promoting it, as the build does. NOT rerun on the live grids (decision 65), because it spends about 85-100 probes and 900 reports per arrival against the published 32 and 288 (flat probe and warm-start spend 48 probes), so it is not budget-matched; it verifies at the leaf's parent level only. | No stored row or figure changes (default `repair: all`). Bernoulli, n = 10<sup>3</sup>, b = 3, 5 seeds, churn 10 % / 30 % every 200 tasks, published -> fixed: specialist 0.846 / 0.851 -> 0.882 / 0.885 (no churn: 0.897), heavy-tail 0.545 / 0.540 -> 0.722 / 0.724 (no churn: 0.730). Restricting the families without the extra probes gains nothing. |
| 37 | 2026-11-11 | In a short tree node (fewer than r children) MIDIAN filled the missing verification reporters with the first child's representative, a member of that child's own subtree, so a candidate could be reported on from its own subtree. Affects r = 5 arms, n = 5,000 and n = 20; found in the same audit. | Labelled variant `midian{pad: others}`, POST-HOC, code only: the other live children's representatives are cycled; an only child is not verified. Not rerun. | None stored. Bernoulli, 10 seeds: identical without liars and where no node is short; with liars -0.004 to +0.006, within noise. |
| 38 | 2026-11-11 | Three presentation choices, found in an audit after the figures were drawn: the bandit pool replaced plain `linucb_honest` by `linucb_honest[bonus=own]` even where the plain arm ran and was stronger (live n = 10<sup>2</sup>, b = 3: 0.764 against 0.752); Figure I took its pooled bars as the best by mean over the max-lie grid's arms only, leaving out the claim-free members that A_max_lie keeps; and E, F, H and F_max_lie drew MIDIAN's no-framework line at its honest value over the cartel bars. | POST-HOC (decision 62), `*_new` builds only: `pools.POOLS_NEW` keeps plain LinUCB (a cell where it never ran says so in the csv; its seeds 4-10 at live 10<sup>4</sup> / 10<sup>5</sup> are the `linucb_plain_*_s4_10` grids, decision 66); I_max_lie takes A_max_lie's cross-fitted pooled bars; MIDIAN's line is drawn per regime, and F_max_lie uses the cartel lines. | Originals unchanged. The corrections do not all move one way. 10-seed build, towards the rivals: live 10<sup>2</sup> best bandit 0.752 -> 0.764 (b = 3), 0.773 -> 0.793 (b = 5), cartel b = 1 0.680 -> 0.690; Figure I at 10<sup>4</sup> best bandit 0.761 -> 0.777; MIDIAN's line over cartel bars at live 10<sup>2</sup> 0.782 -> 0.774. Towards MIDIAN: live 10<sup>2</sup> honest b = 1 best bandit 0.688 -> 0.683 (the cross-fit picks plain LinUCB on 7 seeds and it loses on the held-out one); Figure I at 10<sup>4</sup> best learned 0.741 -> 0.721; MIDIAN's line over cartel bars at live 10<sup>4</sup> / 10<sup>5</sup> +0.002 (F_max_lie 0.821 -> 0.823) and RouterEval m = 100 / 1,000 +0.005 / +0.002. Figure H at m <= 1,000: the honest line has 10 seeds and the cartel line 5 (as the bars), so the step at m = 10 (0.735 -> 0.708) is the seed set, not the regime (both are 0.708 on the shared 5). |
| 39 | 2026-11-11 | Three defects found in a code audit, fixed for FUTURE rows only (decision 67); stored rows are not recomputed. (a) `route_to_k_majority` returned its k agents in arbitrary order, and the runner's `misroute_to_liar` reads the first, so the metric described an arbitrary one of the k, not the top declarer. (b) The BM25 score summed query terms in set order, which depends on the Python hash seed, so two descriptions whose float32 sums sit within rounding could rank differently between processes. (c) The LLM answer memo's periodic refresh could replace an answer the process had already served by another process's answer to the same prompt, so two methods in one unit could see different answers. Separately, peer-reported halving with audits and `churn_mode: rebuild` audited the wrong probe instances after a rebuild and struck honest reporters; no grid combines the two. | (a) The k agents are returned highest declarer first (ties: lower id). (b) Terms are summed in first-occurrence order. (c) A live refresh never replaces a key the process holds; the startup read is unchanged. Halving audits the instances the world actually probed (`View.probe_index`). | (a) Only `misroute_to_liar` of that rival's future rows changes (every other column was identical in 45 paired runs); in 36 Bernoulli configurations it rose in 26 and fell in 10 (-0.12 to +0.34), so the stored values mostly UNDERSTATE this rival's liar misrouting. It is drawn in no figure. (b) Framework rows with a BM25, hybrid or uncached fusion shortlist can differ in near-tie cases, in no fixed direction; no MIDIAN arm uses BM25. (c) Live-backend rows of any method, only where two processes generated one prompt at the same time with different text; no fixed direction. |
| 40 | 2026-11-11 | Figure H's `*_new` build drew MIDIAN's no-framework line at RouterEval m <= 1,000 on 10 seeds when honest but on 5 under the cartel (the bars use 5), so the step between the two lines mixed regime and seed set (noted in erratum 38). | POST-HOC (decision 67), `*_new` only: each regime's MIDIAN line is drawn on the seeds it has in both regimes (1-5); oracle and random are unchanged (at m <= 1,000 they still use 10 seeds). | Originals unchanged. Honest line: m = 10 0.735 -> 0.708, m = 100 0.661 -> 0.665, m = 1,000 0.689 -> 0.686: towards the frameworks at m = 10 and 1,000, towards MIDIAN at m = 100. In the same change, with no number moving: the erratum-30 grids are a fixed set and an incomplete one stops the build (no automatic switch back to old rows); the completeness check compares planned row ids. |
| 41 | 2026-11-16 | Peer-reported halving with audits made no probe at b = 1. The audit share left the tournament n*b*(1-rate) probes, fewer than one per agent, so round 0 was skipped and every family returned agent 0; the row reported that one agent's success under the method's name (581 stored rows in 13 grids, from n = 20 to 10<sup>7</sup>; found on the first 10<sup>5</sup> de-cloned halving rows). | Post-hoc (decision 84, commit 65494e2): below one probe per agent the tournament runs on a random subset, one probe each, sized so the audits stay inside n*K*b. Unchanged wherever the budget covers every agent. The affected cells are rerun under new grid names (`configs/grids/halving_b1.yaml`, `<grid>_b1`); the zero-probe rows stay in their source grids and are recognised by `build_probes` = 0. | No figure draws halving with audits. The rival gets stronger: first reruns, success old -> new at 0% / 50% liars: LLMRouterBench 0.454 -> 0.570 / 0.502, RouterEval 5k 0.508 -> 0.587 / 0.554. |
| 42 | 2026-12-01 | The `oracle` line is not an upper bound. It sends each family to the agent with the highest measured skill, so on a finite stream another agent can do better on those tasks, and a router that switches agents can beat it: de-cloned 10<sup>4</sup> specialist, best stored row 0.900 against the oracle's 0.874. `methods.md` and archive/SPEC.md called it the ceiling (archive/DEVIATIONS.md already noted that it is not a realized-success ceiling). | Post hoc (decisions 116-118, 120): two strict bounds from every agent's outcome on the same stream (`run.bound_line`, arm `oracle_bound`, grids `oracle_bound_*`): the best single agent per family (bounds every router that keeps one agent per family: oracle, declared argmax, halving) and any agent solving the task (bounds every router). The any-agent bound is drawn in the `*_new` figures only; originals unchanged. `methods.md` now calls the oracle a reference line. | Mean over seeds, per-family / any-agent / old oracle: live specialist 10<sup>3</sup> 0.864 / 0.959 / 0.860, 10<sup>4</sup> 0.882 / 0.960 / 0.863; de-cloned specialist 10<sup>3</sup> 0.934 / 0.998 / 0.881, 10<sup>4</sup> 0.957 / 0.999 / 0.874, 10<sup>5</sup> (3 seeds) 0.971 / 1.000 / 0.882; de-cloned bimodal 10<sup>4</sup> 0.896 / 0.998 / 0.775. No stored row exceeds the any-agent bound (93,131 rows; closest 0.027 below). 21 of 15,417 rows of one-agent-per-family routers exceed the per-family bound by 0.001-0.003, all in grids written in the FAS campaign (`live_core_n100`, `midian_v_replication`, `fw_appendix`), consistent with row 43; routers that use more than one agent per family may exceed it, and 68 rows do, by at most 0.003 (MIDIAN 19, LLM supervisor 19, others 30). On the de-cloned populations the best stored row sits 0.10-0.22 below the any-agent bound (mean over seeds of the per-population best). |
| 43 | 2026-12-01 | Rerunning a stored live cell does not always reproduce its row exactly, as `reproducing.md` said. The merged LLM memo holds 288,744,939 prompts; 42,470,624 of them are stored in more than one shard, and 2,921,715 of those (1.01 % of all prompts) carry a different final answer in different shards: 2,921,704 within FAS-campaign shards only, where many processes answered the same prompt concurrently (greedy decoding is not batch-invariant, the likely cause), and 11 within this machine's. At startup a reader keeps the last-sorted shard's answer (`llm_client._refresh`), which need not be the one the stored row saw. Found when one oracle on one population and stream was stored as 0.857, 0.870 and 0.863 (`fw_appendix` beta 0 / 0.25 and `fw_appendix_dd`, same row ids). | `reproducing.md` now says a rerun reproduces rows written from the current memo exactly and FAS-campaign rows only to about 0.01. No code change. | No stored row changes. FAS-campaign rows can carry noise of this size (the example spans 0.013); the 21 rows of one-agent-per-family routers 0.001-0.003 above the strict family bound (row 42) are consistent with it. |
| 44 | 2026-12-01 | The two cost-scaling grids, `bernoulli_scale` and `replay_scale`, predate code changes that the 11-05 parity check found (20 stored rows not reproduced: MIDIAN's cost counters and several rivals' success). Both feed the cost exponents. | Post hoc (decision 122): rerun under today's code as `bernoulli_scale_rerun` / `replay_scale_rerun` (`configs/grids/scale_rerun.yaml`; kNN / MLP left out, decision 102); stored rows untouched. | On the shared cells every per-task comparisons / messages / hops exponent is unchanged (MIDIAN w/o defenses b = 3: n<sup>0.132</sup> Bernoulli, n<sup>0.155</sup> combined; flat and declared n<sup>1.000</sup>): `load.py` already adds the observe charge to rows without it. What moves there: the build exponents of the audit-free variants (combined, b = 3: w/o audits reports 1.030 -> 1.062, total communication 1.027 -> 1.054; its r = 5 variant 1.027 -> 1.054 / 1.025 -> 1.044; Bernoulli r = 5 1.001 -> 0.990) and verify-on-claim's combined per-task total communication (b = 1 0.100 -> 0.081). The quoted n<sup>0.136</sup> / n<sup>0.112</sup> were already superseded by erratum 24. With the cells only the rerun has (below), full MIDIAN's combined build exponent rises, b = 3 1.078 -> 1.254 (reports, probes and total), w/o audits 1.030 -> 1.186; at b = 1 (two values of n) full MIDIAN's build falls 0.849 -> 0.548 and its per-task comparisons rise 0.030 -> 0.068; the quoted w/o-defenses exponents stay 0.132 / 0.155. Success moves both ways on 1-3 seeds: rivals' per-cell means -0.05 to +0.06, MIDIAN's audit and defense ablations -0.016 to +0.021; full MIDIAN and MIDIAN w/o verification are identical; no reported number reads these success values. The rerun also adds what the stored grids never had: on replay full MIDIAN, its ablations and peer-reported halving at 10<sup>4</sup>-10<sup>6</sup>; the rerun's 26 Bernoulli rows at n = 10<sup>7</sup>, seeds 2-3, were not planned (written by the `--seeds` override, decision 127; same code, more seeds, kept in the fits above). |

Rival note (2026-09-22): the warm-start bandit scores higher under the cartel than honest at n = 10<sup>4</sup> and
10<sup>5</sup> (+0.04), because its declared-skill prior is too pessimistic on honest self-ratings; the lie clips liars'
prior failure count to zero. Reported as pre-registered; stated beside any honest-vs-cartel comparison of this arm.

Rival note (2026-11-29, decision 115, post hoc): `disrouter_cascade` scores below random wherever claims are noisy
across many distinct agents. It hands each task to the first agent, in ascending order of mean declared skill, whose
claim for the family reaches tau = 0.7 (else the highest declarer); with noisy claims that is often a weak agent whose
claim crossed the threshold by noise. At β = 0 it scores 0.11-0.15 against random 0.22-0.43 on the de-cloned live
populations (`declone_n1000_def`, `declone_n10k_def`) and 0.06-0.10 against 0.08-0.37 on calibrated replay
(`replay_1e6_split_cal`), but 0.44-0.75 against 0.24-0.43 on the cloned live population (`live_f1_n1000`). Under the
low-skill cartel it scores higher than honest, consistent with the liars' inflated claims moving them back in the order.
tau was never tuned; the `disrouter_tau_*` grids (`configs/grids/disrouter_tau.yaml`) sweep tau = 0.5-0.9 on Figure B's
calibrated cells at b = 3, seeds 1-10. Honest / cartel success, tau = 0.7 (stored) -> best tau (0.9; 0.8 for RouterEval
under the cartel): Bernoulli 10<sup>7</sup> 0.358 / 0.541 -> 0.397 / 0.550, replay 10<sup>6</sup> 0.076 / 0.223 -> 0.092
/ 0.239, RouterEval 5k 0.293 / 0.640 -> 0.335 / 0.641, LLMRouterBench 0.506 / 0.607 -> 0.523 / 0.618. The best learned
router's bar at those cells is 0.75-0.93, so a tuned cascade changes no figure; the tau rows are drawn nowhere.

## The MIDIAN rename (2026-09-24)

The full method is now called MIDIAN and the variants are its ablations. Nothing measured changed: the figure CSVs
regenerated on the renamed rows match the pre-rename ones value for value (737 rows, 0 differing), and 216 stored rows
rerun under the new keys are bit-identical.

| before | method key before | now | method key now | analysis label |
|---|---|---|---|---|
| MIDIAN-VA | `midian_va` | **MIDIAN** | `midian` (params `{}`) | `midian` |
| MIDIAN-A | `midian_a` | MIDIAN w/o verification | `midian{"verify": false}` | `midian_wo_verify` |
| MIDIAN-V | `midian_v`, `midian{"verify": true, "cached": true}` | MIDIAN w/o audits | `midian{"audit": false}` | `midian_wo_audit` |
| MIDIAN (plain, pre-registered) | `midian` | MIDIAN w/o defenses | `midian{"audit": false, "verify": false}` | `midian_wo_defenses` |
| MIDIAN-SH / MIDIAN-SHA | `midian_sh` / `midian_sha` | withdrawn | — | — |
| framework shortlist "VA cohort" | `retrieval: midian_va` | MIDIAN cohort | `retrieval: midian` | source key `va_cohort` (unchanged) |
| framework shortlist "V cohort" | `retrieval: midian` | cohort of MIDIAN w/o audits | `retrieval: midian_wo_audit` | not drawn |

- One class, `midian/methods/midian.py`, with two flags: `Midian(audit=True, verify=True)` is MIDIAN; each flag switches one
  defense off.
- `midian/methods/keys.py` is the one place that knows the old keys; every loader reads stored rows through it, and the
  runner seeds a world with the legacy key so a rerun reproduces the stored rows.
- The stored rows were re-keyed once (1,049,487 CSV rows and 35,407 row files); every changed or removed original was
  first copied to a `_premigration_v2/` backup in its results directory, and a sentinel file prevents a second pass. The
  withdrawn MIDIAN-SH / SHA rows exist only in those backups.
- The reference of every paired analysis is MIDIAN w/o defenses, the same arm as before the rename.
- Grid and directory names (`va_b_*`, `*_verified_va*`, `paired_vs_midian.csv`, ...) are identifiers and keep their
  spelling. Documents in [archive/](archive/README.md) keep the names of their date.

## What did not move

Through errata 25-30 and the rename: the oracle, random, every MIDIAN-family number, the flat-probe, declared and
supervisor arms on the live backend; the low-skill collusion results; the by-shape result (frameworks on the oracle
where skill is legible from a self-description, far below it on specialist populations); every external comparison on
RouterBench, RouteLLM, RouterEval and LLMRouterBench's own protocols; the MIDIAN-side energy numbers. Erratum 30 changes
only non-live rows, and on the live backend nothing changes.

## Row ids of grids that name data files

Eleven bernoulli grids pass a file under the data root in `backend_kwargs` (`calibrate_from: $RTE_DATA/populations/...`).
Their row ids used to hash the **expanded** path, so the same row had a different id on every machine and every stored
row carried an absolute path. `midian.run.row_id` now hashes `backend_kwargs` as the configuration writes them (the
unexpanded `$RTE_DATA/...` string). `scripts/checks/migrate_rte_data_ids.py` rewrites the stored rows of those eleven
grids once, dry run by default: each row gets the unexpanded `backend_kwargs` and its new row id, every other field is
written back byte-identical, the originals are first copied to `_premigration_rte_data_v1/` in the results directory,
and a sentinel prevents a second pass; it refuses to change anything if a stored id does not recompute or two rows would
collide. No value changes and no other grid's ids move. `tests/golden/grid_fingerprints.tsv` flags the eleven grids as
`rte_data_dep`, and `tests/golden/grid_fingerprints_d1.tsv` holds their new fingerprints.

## Reproducing stored rows exactly

The kNN rows of `rivals_b_n10k` (cartel), `rivals_b_n100k` and `routereval5k_norep_cal` (cartel) were produced with
batched MiniLM embeddings (`RTE_EMBED_BATCH=1`), which differ from the per-prompt path by at most 2.4e-7 and gave
identical neighbour sets on every query checked. Rerun those rows with `RTE_EMBED_BATCH=1` at commit 2743d21 to
reproduce them bit for bit (see below); the same reruns could also run MiniLM on a GPU in fp32 (`RTE_MINILM_CUDA=1`),
which is the other setting to match.
The seeds 4-10 kNN rows (`*_s4_10`, read only by the `*_new` figures) mix both paths in `rivals_b_n100k_s4_10`: some
cells were computed batched and the rest per-prompt (reruns after memory and walltime failures were per-prompt); the
exact per-cell list is taken from the job logs when the grid completes. Every other `*_s4_10` kNN row is per-prompt.
Since 2026-11-14 the batched path makes one MiniLM call per probe slot (the j-th probe of every agent-family cell)
instead of one call per budget. Budgets nest, so a unit that runs b = 3, 1, 5 encodes five slots once (8 M prompts
instead of 14.4 M at n = 10^5), and a vector depends only on its slot's texts, never on which budgets ran before in the
process. A slot vector differs from the earlier one-call-per-budget vector by float rounding (largest measured
difference 2.4e-7): kNN and kNN-online rows were identical before and after on every cell checked (`declone_n1000_def`
specialist, 0 and 50% liars, seeds 1-10, and one `declone_n10k_def` cell; 99 rows), while MLP rows move within the MLP's
numerical spread, as under any float-level change. Batched rows made before the change reproduce bit for bit at commit
2743d21.
On a GPU (`RTE_MINILM_CUDA=1`) 43 of the same 99 rows differ from the CPU rows. On the 90 rows at n = 10^3, plain kNN
changed 6 of 60 values by one question (0.0033) and kNN-online changed in 9 of 10 rows per budget (success +0.001 to
+0.004 on average, sd 0.006 to 0.012), with no consistent direction.
`declone_n100k` (2026-11-14/15, decisions 76, 77, 80, 81) mixes paths, because the CPU runs did not fit the walltime.
Its `mlp_router` rows (all 18) were made with `RTE_MLP_TORCH=1 RTE_MINILM_CUDA=1 RTE_EMBED_BATCH=1`: MiniLM and the fit
ran in torch on a GPU, while the `mlp_router` rows of `declone_n1000*` and `declone_n10k*` use the library fit on CPU.
The two fits agree only within the MLP's numerical spread, so the 10^5 MLP rows are not bit-comparable with the smaller
sizes. Its `knn_router` and `knn_router[online]` rows used CPU MiniLM for: seed 1 at 0% liars (all budgets); seeds 2 and
3 at 0% liars and seed 1 at 50% liars (b = 3 and b = 1). They used GPU MiniLM (`RTE_MINILM_CUDA=1`) for the b = 5 rows
of those three units and for every row of seeds 2 and 3 at 50% liars. The size of the CPU / GPU difference is the one
measured above.
`RTE_TEXT_PROCS`, `RTE_OUTCOME_CACHE`, `RTE_RG_CACHE` and `RTE_FW_PARALLEL` produce identical rows (same texts, outcomes,
tasks and picks; the framework prefetch is tested for identical picks).

## Copied rows, mixed paths and rows not run (2026-11-25 to 11-29)

Rows copied by row id (decision 100). A row id hashes the cell, method, parameters and seed but not the grid, so a row
stored under another grid with the same id is the same computation. 563 such rows were copied by exact id into the grids
that plan them, never over a stored row: 200 `bernoulli_scale_v5` rows (`linucb_honest` and `disrouter_cascade`,
n = 10<sup>7</sup>, b = 1, β = 0.5 low-skill cartel, seeds 1-100) from `pool_fill_bernoulli_1e7`; 360 self-described
`live_f1_n1000` rows (`knn_router` and `mlp_router` from `learned_f1`, `linucb_honest` from `variants_f1`); and 3
`llm_supervisor` rows of `live_f1_core_s6_10` (specialist, β = 0.5 low-skill cartel, seeds 8-10) from
`fw_live_n1000_lowskill`. The lists are `$RTE_DATA/logs/cpu_fill_20261125/copied_*.txt`. No value changes; reruns of
the same code are deterministic (the 300 β = 0 rows at n = 10<sup>7</sup>, b = 1 that `bernoulli_scale_v5` recomputed,
`oracle`, `linucb_honest` and `disrouter_cascade` on 100 seeds each, whose inert liar tag gives them another id, match
`pool_fill_bernoulli_1e7` in success and probe counts).

The `mlp_router` rows of `live_f1_n1000` come from two versions of the fit. The self-described rows (copied from
`learned_f1`) were computed on 2026-09-03 with the dense design matrix, the programmatic rows on 2026-11-28/29 with the
sparse one (commit 248b143). `knn_router` and `linucb_honest`, which do not read declarations, are identical across the
two declaration sources on all 120 paired rows each; `mlp_router` differs on every one of its 120 pairs, by +0.0027 on
average (sd 0.0132, programmatic higher). That is the MLP's numerical spread, not an effect of the declaration source.

`replay_mirror_live_f1_n1000` (historical, read by no figure) mixes the two embedding paths: the 142 units listed in
`$RTE_DATA/logs/cpu_fill_20261125/mirror_plain_units.txt` ran per-prompt, among them 30 of the 240 `knn_router` units
and 29 of the 240 `mlp_router` units; every later unit ran with `RTE_EMBED_BATCH=1` (from 2026-11-25 15:32). Of its
arms only the kNN and MLP routers embed prompts. The two paths are compared under "Reproducing stored rows exactly":
embeddings within 2.4e-7, kNN identical on every cell checked, MLP within its numerical spread.

`replay_scale` (replay cost scaling, n = 10<sup>4</sup> to 10<sup>6</sup>) has no `knn_router` or `mlp_router` row above
n = 10<sup>4</sup> (decision 102): one row takes 7-14 h at 10<sup>4</sup> on one CPU (the MLP bimodal seed-2 row took
38,624 s) and was projected at 3-6 days at 10<sup>5</sup>, past the 3-day unit cap. The 18 rows at 10<sup>4</sup> are
stored; the 36 at 10<sup>5</sup> and 10<sup>6</sup> were not run, and `cluster/ops/inventory.py` lists them as by
design. These two arms therefore have one size in this grid, not a scaling curve.

The README's n = 10<sup>5</sup> pair ("MIDIAN holds 0.84 / 0.83") is Figure A's original build (`A_live_stacked.csv`,
b = 3: 0.836 honest, 0.828 under the β = 0.5 low-skill cartel), on seeds 1-3 of `live_n100k` with `midian{}`. The
10-seed build (`A_live_stacked_new.csv`: seeds 4-10 from `live_n100k_s4_10`, the fixed MIDIAN of erratum 32 at
β > 0) gives 0.821 / 0.823. The README named no seed count for that pair; since 2026-11-29 it quotes the 10-seed pair,
0.82 / 0.82 (decision 110). Its n = 10<sup>3</sup> pair rounds to 0.81 / 0.81 in both builds.

Rows not planned (decision 125, 2026-12-01). The fill units of decision 99 for `bernoulli_scale_v5` at n =
10<sup>6</sup> (seeds 1-200) also ran the grid's two n = 10<sup>7</sup> blocks (β = 0 and β > 0) for their seed, because
`midian.run` applied a unit's `--seeds` to every block (fixed 2026-12-01, decision 127); those blocks plan seeds 1-100. The
2,998 rows written there for seeds 101-200 (`oracle`, `linucb_honest`, `disrouter_cascade`, b = 1 and 3, all five
regimes; 2026-11-25 to 11-27) were moved unchanged to `$RTE_DATA/results/_unplanned_seeds_20261201/` (listed in its
`MANIFEST.txt`). Left in place, they entered the first rebuild of the `*_new` figures on 2026-12-01 (the committed
2026-10-16 build predates them): Figure B's Bernoulli 10<sup>7</sup> best bandit fell from 0.938 to 0.622 (honest, b =
3), since only plain LinUCB has rows on those seeds, and `B_max_lie_new` lost its Bernoulli tick, which needs every
claim reader on every seed. The inventory compares planned rows against the disk, so it never flags rows beyond the
plan. A scan of every grid finds 70 more unplanned rows, read by no figure and left in place: 26 in
`bernoulli_scale_rerun` (row 44), 16 in `fw_appendix` (n = 100) and 28 in `fw_k_sensitivity` (n = 1,000), both seeds 4-5
from the FAS campaign, read by `dedup_compare`.

Energy across machines (decision 126). Figure D turns each framework's wall-clock time per task, relative to AutoGen,
into supervisor calls (`energy.py`), which holds only when the frameworks were timed on one machine. The 36
`fw_magentic_one` rows of `fw_live_n1000` run on the new machine (2026-11-09/10, to bring the arm to 10 seeds) took
about 1.4 s per task, against about 19 s for its 204 FAS-campaign rows; a rebuild that pools them lowers the
costliest-framework edge from 219.8 J to 193.8 J and raises MIDIAN's break-even by 13 %. `D_energy_per_query_new`
therefore stays the 2026-10-16 build, in which every framework was timed on FAS, and has no `_dd_new` twin (the dd
build's D is identical).

Follow-up (2026-12-01, decisions 131 and 132). `energy.py` now holds each framework's supervisor wall-clock as measured
on the FAS machine (`FAS_WALL_CLOCK`), so rows timed elsewhere no longer move D, `D_energy_per_query_new` or the energy
values of `paper_numbers.py`; rebuilt from the rows, D and `D_energy_per_query_new` equal the committed files, and the
dedup build draws no D. `cluster/ops/inventory.py` now lists rows beyond the plan in `INVENTORY.md` (the 70 above on
2026-12-01). The 5,000 `bernoulli_scale_v5` and 4,774 `replay_scale_v5` rows of the 2026-11-25 to 11-27 fills had stayed
in `rows.d`, out of the scale matrices, because both grids' `.merge_owner` reserved `rows.csv` for a FAS-era merger;
merged on 2026-12-01 (the previous files are in `$RTE_DATA/results/_preconsolidate_20261201/`), they change no drawn
value.
