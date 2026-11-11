# Errata and changes

The current state of every correction that affects a reported number or how the stored rows are read. The full, dated
record (errata 1-30, every number that moved, the pre-registration verdicts) is
[archive/CHANGES_AND_ERRATA.md](archive/CHANGES_AND_ERRATA.md); every departure from the original specification is in
[archive/DEVIATIONS.md](archive/DEVIATIONS.md).

## Errata 25-38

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

Rival note (2026-09-22): the warm-start bandit scores higher under the cartel than honest at n = 10<sup>4</sup> and
10<sup>5</sup> (+0.04), because its declared-skill prior is too pessimistic on honest self-ratings; the lie clips liars'
prior failure count to zero. Reported as pre-registered; stated beside any honest-vs-cartel comparison of this arm.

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
identical neighbour sets on every query checked. Rerun those rows with `RTE_EMBED_BATCH=1` to reproduce them bit for bit;
the same reruns could also run MiniLM on a GPU in fp32 (`RTE_MINILM_CUDA=1`), which is the other setting to match.
The seeds 4-10 kNN rows (`*_s4_10`, read only by the `*_new` figures) mix both paths in `rivals_b_n100k_s4_10`: some
cells were computed batched and the rest per-prompt (reruns after memory and walltime failures were per-prompt); the
exact per-cell list is taken from the job logs when the grid completes. Every other `*_s4_10` kNN row is per-prompt.
`RTE_TEXT_PROCS`, `RTE_OUTCOME_CACHE`, `RTE_RG_CACHE` and `RTE_FW_PARALLEL` produce identical rows (same texts, outcomes,
tasks and picks; the framework prefetch is tested for identical picks).
