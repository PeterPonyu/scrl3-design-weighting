# The protocol for confirmation data: fixed

Fixed on 2026-11-26 04:17:50 (section 4.6 of DESIGN_STUDY.md, point 7). Section 4.6 and the code below may not change from here on; code/protocol_confirm.py checks every hash before it runs, and that the harness functions listed are those of the commit recorded. The adapter's hash is added once it exists (code/protocol_fix.py --adapter), before any confirmation result is read.

```json
{
 "fixed": "2026-11-26 04:17:50",
 "R_A": 6,
 "R_B": 12,
 "claim": "designs that act on end populations, carried by design A on the six tier-1 datasets (rules S, P, K and L); design B on the in-vivo experiment beside, deciding nothing, with its expectation: the guard fails or q is above 1",
 "synthetic_check": {
  "passes": false,
  "failed": [
   "design A: condition 4",
   "design O: condition 2",
   "design O: condition 4"
  ],
  "design_A_conditions_of_recovery_hold": true,
  "ruling": "section 13 of REVIEW_COORDINATOR_2026-11-24.md: the verdict stands (failed on design O); the claim narrowed to designs on end populations; fixed on design A; the jackknife stays at R_A = 6 (it overstates the draws' part by about 1.8 there)"
 },
 "harness_commit": "e89f0c1d9f1136e929e7747d3c433759cc83d6a7",
 "harness_functions_used": {
  "benchmark/scores.py": [
   "brier",
   "by_clone",
   "correction_strata_plugin"
  ],
  "benchmark/truth.py": [
   "fill_missing",
   "load",
   "read_obs",
   "manifest",
   "cohort_clones"
  ]
 },
 "section_4_6_sha256": "e636201385cd98308c7fe786e6d2be74ffefdee0c5a7abd38603021b40fb3f80",
 "code_sha256": {
  "code/protocol_b.py": "520a314b7a289b7b64d40951978ad189609a512c734a6404ad5962c4ad3164cf",
  "code/protocol_synthetic.py": "d78a4ab73b2449c6ff9a1553989fe5ab5876645ca3a20bf6e8612d98bebeda34",
  "code/protocol_planning_run.py": "e7df7742088b4136938527c53376fe0bdf90128b90e96c565aa26ee5c62fe183",
  "code/protocol_confirm.py": "18d0a4c0247d2fcd95c0cddb049dd3c85a603ca0825ac3f73d2d5bc095092491",
  "code/protocol_fix.py": "a89f62f600772e39636c99e19626706eb295cbeb171873244579a361b436fb15",
  "code/run_protocol_point5.sh": "29e89c378bda66cc7c24bff99432d5c4c732fb40a9f4daf32cc88a539cc81dc7",
  "code/test_b.py": "6160983adc4a7ce86ddfbd14f62069dc7a75642d451b9532f21b47bbc069a07e",
  "code/jumplib.py": "b5ad417b8beeb81dedc2578a5c5c01eee469d68191f42500c5ce8cffcbd87d73",
  "code/machine.py": "55309c61eb5faccd0785cb3b4dbeeae923af347eafeac106e9a1247b774fdd11",
  "code/protocol_adapter.py": "d7830f2c0b8b6b9fce6a464ef93c3653b050c53481be9be0f7a741781eae11b1"
 },
 "point5_results_sha256": {
  "results/protocol/synthetic/analysis.json": "8917f3c9827bf9b09dc5c7fea081018e1e8d70ee05445b573ebf254192ee60b1",
  "results/protocol/planning/analysis.json": "78ac41fe0891643313f2209c9b8897a9273fd28de4c6cfeb2818c1dc2ea67b6d"
 },
 "adapter_added": "2026-11-30 22:25:48"
}
```
