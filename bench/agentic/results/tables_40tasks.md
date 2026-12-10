### Pass rate (pass@1 per run)

| run | stack | passed | finished | run wall (s) | generated tokens | tokens/s (run) | tasks/hour |
|---|---|---|---|---|---|---|---|
| gcpu_r1 | gcpu | **34/40** | 40 | 866 | 169879 (re-tok.) | 196 | 166 |
| gcpu_r2 | gcpu | **34/40** | 40 | 275 | 137653 (re-tok.) | 501 | 524 |
| gcpu_r3 | gcpu | **36/40** | 40 | 309 | 151669 (re-tok.) | 491 | 466 |
| gcpu_r4 | gcpu | **33/40** | 40 | 326 | 155064 (re-tok.) | 476 | 442 |
| gcpu_r5 | gcpu | **35/40** | 40 | 278 | 148704 (re-tok.) | 536 | 519 |
| base_r1 | baseline | **36/40** | 40 | 251 | 134888 | 537 | 573 |
| base_r2 | baseline | **35/40** | 40 | 392 | 184115 | 470 | 368 |
| base_r3 | baseline | **38/40** | 40 | 273 | 145441 | 533 | 527 |
| base_r4 | baseline | **34/40** | 40 | 284 | 134109 | 473 | 508 |
| base_r5 | baseline | **34/40** | 40 | 356 | 151993 | 427 | 404 |
| basebj_r1 | baseline-bashjail | **34/40** | 40 | 430 | 210269 | 489 | 335 |
| basebj_r2 | baseline-bashjail | **36/40** | 40 | 351 | 173180 | 493 | 410 |

### Per stack, over runs

| stack | runs | passed per run | mean | sd | pooled pass rate | tasks passed in every run | tasks never passed | failures: wrong final / turn limit / context full | turns cut off at max_new | denied calls |
|---|---|---|---|---|---|---|---|---|---|---|
| gcpu | 5 | 34, 34, 36, 33, 35 | 34.40 | 1.14 | 86.0% | 30 | 1 | 12 / 13 / 3 | 3 | 28 |
| baseline | 5 | 36, 35, 38, 34, 34 | 35.40 | 1.67 | 88.5% | 28 | 1 | 7 / 11 / 5 | 4 | 56 |
| baseline-bashjail | 2 | 34, 36 | 35.00 | 1.41 | 87.5% | 32 | 2 | 3 / 5 / 2 | 6 | 0 |

### Per task

Per run: P = pass, f = wrong final answer, t = stopped at the 40-turn limit, c = context full. Wall = median task wall time over the stack's runs (GCPU: concurrent jail worker runs only).

| task | category | diff. | gcpu (5 runs) | baseline (5 runs) | baseline-bashjail (2 runs) | wall gcpu (s) | wall baseline (s) |
|---|---|---|---|---|---|---|---|
| 01_stats_median | py-bugfix | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 16 | 17 |
| 02_lru_cache_recency | py-bugfix | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 32 | 36 |
| 03_dotenv_quoted_values | py-bugfix | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 39 | 45 |
| 04_config_merge_isolation | py-bugfix | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 57 | 61 |
| 05_paginator_page_count | py-bugfix | easy | PfPPf 3/5 | ftfft 0/5 | tP 1/2 | 92 | 78 |
| 06_money_rounding_allocation | py-bugfix | medium | fffff 0/5 | PfPtP 3/5 | ff 0/2 | 60 | 111 |
| 07_retry_backoff_policy | py-bugfix | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 53 | 58 |
| 08_build_order_false_cycle | py-bugfix | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 38 | 45 |
| 09_calc_python_semantics | py-bugfix | hard | PtPtt 2/5 | cPtPP 3/5 | tP 1/2 | 249 | 105 |
| 10_business_days_arith | py-bugfix | hard | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 48 | 56 |
| 11_tidy_dry_run | py-feature | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 35 | 41 |
| 12_report_markdown | py-feature | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 30 | 31 |
| 13_inventory_validation | py-feature | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 35 | 48 |
| 14_fetch_retry | py-feature | medium | PPPPP 5/5 | PPPtP 4/5 | PP 2/2 | 56 | 55 |
| 15_lru_ttl | py-feature | medium | PPPPP 5/5 | PPPPP 5/5 | Pc 1/2 | 83 | 97 |
| 16_textpipe_plugins | py-feature | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 50 | 78 |
| 17_todo_filter_sort | py-feature | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 61 | 88 |
| 18_config_include | py-feature | hard | PPPPP 5/5 | PPPPf 4/5 | PP 2/2 | 74 | 83 |
| 19_log_summary | needs-exec | medium | cPctt 1/5 | cPPcP 3/5 | PP 2/2 | 49 | 45 |
| 20_ledger_regressions | needs-exec | hard | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 76 | 66 |
| 21_rename_calc_total | refactor | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 48 | 56 |
| 22_move_helpers_to_util | refactor | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 53 | 55 |
| 23_extract_formatting_helpers | refactor | hard | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 31 | 33 |
| 24_c_ringbuf_prefix | refactor | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 47 | 56 |
| 25_retry_kwonly_backoff | refactor | medium | PfPPP 4/5 | PPPPf 4/5 | PP 2/2 | 41 | 39 |
| 26_split_inventory_core | refactor | hard | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 61 | 61 |
| 27_service_config_update | config-docs | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 29 | 23 |
| 28_makefile_fixes | config-docs | medium | PPPPP 5/5 | PtPPt 3/5 | PP 2/2 | 25 | 59 |
| 29_readme_cli_options | config-docs | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 34 | 36 |
| 30_release_version_bump | config-docs | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 24 | 25 |
| 31_category_totals | shell-data | medium | ttPtP 2/5 | PtPPc 3/5 | Pt 1/2 | 97 | 50 |
| 32_fix_error_report | shell-data | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 45 | 41 |
| 33_clean_users_json | shell-data | hard | PtPPP 4/5 | PPPPt 4/5 | PP 2/2 | 63 | 41 |
| 34_csv_to_jsonl | shell-data | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 9 | 12 |
| 35_errors_per_hour | shell-data | hard | tPPtc 2/5 | PPPPP 5/5 | cP 1/2 | 43 | 27 |
| 36_merge_customer_orders | shell-data | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 18 | 18 |
| 37_queue_sim_sweep | needs-exec | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 16 | 18 |
| 38_find_invalid_records | needs-exec | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 9 | 10 |
| 39_normalize_windows_paths | pwsh-windows | medium | tPftP 2/5 | PcPtP 3/5 | tP 1/2 | 35 | 24 |
| 40_rename_txt_logs | pwsh-windows | easy | fPffP 2/5 | fPPtP 3/5 | ft 0/2 | 7 | 14 |

### Pass rate by category

| category | tasks | gcpu_r1 | gcpu_r2 | gcpu_r3 | gcpu_r4 | gcpu_r5 | base_r1 | base_r2 | base_r3 | base_r4 | base_r5 | basebj_r1 | basebj_r2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| config-docs | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 3 | 4 | 4 | 3 | 4 | 4 |
| needs-exec | 4 | 3 | 4 | 3 | 3 | 3 | 3 | 4 | 4 | 3 | 4 | 4 | 4 |
| pwsh-windows | 2 | 0 | 2 | 0 | 0 | 2 | 1 | 1 | 2 | 0 | 2 | 0 | 1 |
| py-bugfix | 10 | 9 | 7 | 9 | 8 | 7 | 8 | 8 | 8 | 8 | 9 | 7 | 9 |
| py-feature | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 7 | 7 | 8 | 7 |
| refactor | 6 | 6 | 5 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 5 | 6 | 6 |
| shell-data | 6 | 4 | 4 | 6 | 4 | 5 | 6 | 5 | 6 | 6 | 4 | 5 | 5 |

### Agreement between runs (same task, both pass / both fail / differ)

| run A | run B | both pass | both fail | differ | identical turn count | identical call sequence | median index of first differing call |
|---|---|---|---|---|---|---|---|
| gcpu_r1 | gcpu_r2 | 30 | 2 | 8 | 7/40 | 0/40 | 3.0 |
| gcpu_r1 | gcpu_r3 | 34 | 4 | 2 | 9/40 | 0/40 | 3.0 |
| gcpu_r1 | gcpu_r4 | 33 | 6 | 1 | 8/40 | 1/40 | 2 |
| gcpu_r1 | gcpu_r5 | 32 | 3 | 5 | 6/40 | 0/40 | 2.0 |
| gcpu_r1 | base_r1 | 32 | 2 | 6 | 7/40 | 0/40 | 2.0 |
| gcpu_r1 | base_r2 | 32 | 3 | 5 | 6/40 | 0/40 | 3.0 |
| gcpu_r1 | base_r3 | 32 | 0 | 8 | 4/40 | 0/40 | 1.0 |
| gcpu_r1 | base_r4 | 32 | 4 | 4 | 10/40 | 1/40 | 2 |
| gcpu_r1 | base_r5 | 29 | 1 | 10 | 5/40 | 0/40 | 3.0 |
| gcpu_r1 | basebj_r1 | 32 | 4 | 4 | 8/40 | 2/40 | 1.0 |
| gcpu_r1 | basebj_r2 | 33 | 3 | 4 | 4/40 | 0/40 | 1.0 |
| gcpu_r2 | gcpu_r3 | 31 | 1 | 8 | 10/40 | 1/40 | 5 |
| gcpu_r2 | gcpu_r4 | 30 | 3 | 7 | 6/40 | 0/40 | 4.0 |
| gcpu_r2 | gcpu_r5 | 32 | 3 | 5 | 4/40 | 1/40 | 4 |
| gcpu_r2 | base_r1 | 32 | 2 | 6 | 5/40 | 1/40 | 4 |
| gcpu_r2 | base_r2 | 32 | 3 | 5 | 5/40 | 1/40 | 3 |
| gcpu_r2 | base_r3 | 34 | 2 | 4 | 5/40 | 0/40 | 2.5 |
| gcpu_r2 | base_r4 | 30 | 2 | 8 | 4/40 | 2/40 | 2.0 |
| gcpu_r2 | base_r5 | 32 | 4 | 4 | 7/40 | 1/40 | 2 |
| gcpu_r2 | basebj_r1 | 31 | 3 | 6 | 6/40 | 0/40 | 3.5 |
| gcpu_r2 | basebj_r2 | 32 | 2 | 6 | 7/40 | 1/40 | 1 |
| gcpu_r3 | gcpu_r4 | 33 | 4 | 3 | 7/40 | 0/40 | 3.0 |
| gcpu_r3 | gcpu_r5 | 33 | 2 | 5 | 8/40 | 1/40 | 4 |
| gcpu_r3 | base_r1 | 34 | 2 | 4 | 9/40 | 1/40 | 4 |
| gcpu_r3 | base_r2 | 33 | 2 | 5 | 8/40 | 1/40 | 2 |
| gcpu_r3 | base_r3 | 34 | 0 | 6 | 9/40 | 0/40 | 2.5 |
| gcpu_r3 | base_r4 | 34 | 4 | 2 | 6/40 | 3/40 | 2 |
| gcpu_r3 | base_r5 | 30 | 0 | 10 | 7/40 | 1/40 | 2 |
| gcpu_r3 | basebj_r1 | 33 | 3 | 4 | 6/40 | 1/40 | 2 |
| gcpu_r3 | basebj_r2 | 34 | 2 | 4 | 6/40 | 1/40 | 0 |
| gcpu_r4 | gcpu_r5 | 32 | 4 | 4 | 4/40 | 0/40 | 3.0 |
| gcpu_r4 | base_r1 | 32 | 3 | 5 | 3/40 | 0/40 | 3.0 |
| gcpu_r4 | base_r2 | 31 | 3 | 6 | 5/40 | 0/40 | 2.5 |
| gcpu_r4 | base_r3 | 32 | 1 | 7 | 5/40 | 0/40 | 2.0 |
| gcpu_r4 | base_r4 | 31 | 4 | 5 | 4/40 | 0/40 | 2.5 |
| gcpu_r4 | base_r5 | 28 | 1 | 11 | 5/40 | 0/40 | 2.0 |
| gcpu_r4 | basebj_r1 | 32 | 5 | 3 | 5/40 | 1/40 | 2 |
| gcpu_r4 | basebj_r2 | 32 | 3 | 5 | 4/40 | 0/40 | 2.0 |
| gcpu_r5 | base_r1 | 34 | 3 | 3 | 7/40 | 2/40 | 4.5 |
| gcpu_r5 | base_r2 | 32 | 2 | 6 | 6/40 | 0/40 | 1.0 |
| gcpu_r5 | base_r3 | 35 | 2 | 3 | 6/40 | 0/40 | 2.0 |
| gcpu_r5 | base_r4 | 32 | 3 | 5 | 8/40 | 1/40 | 2 |
| gcpu_r5 | base_r5 | 30 | 1 | 9 | 5/40 | 1/40 | 2 |
| gcpu_r5 | basebj_r1 | 33 | 4 | 3 | 8/40 | 0/40 | 1.5 |
| gcpu_r5 | basebj_r2 | 32 | 1 | 7 | 3/40 | 1/40 | 0 |
| base_r1 | base_r2 | 32 | 1 | 7 | 8/40 | 1/40 | 3 |
| base_r1 | base_r3 | 36 | 2 | 2 | 8/40 | 0/40 | 2.0 |
| base_r1 | base_r4 | 33 | 3 | 4 | 11/40 | 1/40 | 5 |
| base_r1 | base_r5 | 31 | 1 | 8 | 4/40 | 1/40 | 2 |
| base_r1 | basebj_r1 | 33 | 3 | 4 | 9/40 | 0/40 | 2.5 |
| base_r1 | basebj_r2 | 33 | 1 | 6 | 6/40 | 1/40 | 1 |
| base_r2 | base_r3 | 34 | 1 | 5 | 7/40 | 0/40 | 1.5 |
| base_r2 | base_r4 | 32 | 3 | 5 | 4/40 | 1/40 | 2 |
| base_r2 | base_r5 | 32 | 3 | 5 | 9/40 | 0/40 | 2.0 |
| base_r2 | basebj_r1 | 32 | 3 | 5 | 5/40 | 0/40 | 2.0 |
| base_r2 | basebj_r2 | 33 | 2 | 5 | 2/40 | 0/40 | 1.0 |
| base_r3 | base_r4 | 33 | 1 | 6 | 5/40 | 0/40 | 2.0 |
| base_r3 | base_r5 | 33 | 1 | 6 | 5/40 | 2/40 | 3.0 |
| base_r3 | basebj_r1 | 34 | 2 | 4 | 7/40 | 1/40 | 0 |
| base_r3 | basebj_r2 | 34 | 0 | 6 | 4/40 | 1/40 | 0 |
| base_r4 | base_r5 | 29 | 1 | 10 | 2/40 | 1/40 | 2 |
| base_r4 | basebj_r1 | 32 | 4 | 4 | 8/40 | 1/40 | 2 |
| base_r4 | basebj_r2 | 32 | 2 | 6 | 6/40 | 1/40 | 2 |
| base_r5 | basebj_r1 | 29 | 1 | 10 | 5/40 | 1/40 | 0 |
| base_r5 | basebj_r2 | 31 | 1 | 8 | 3/40 | 1/40 | 0 |
| basebj_r1 | basebj_r2 | 32 | 2 | 6 | 5/40 | 1/40 | 3 |

### Time per task (s, wall from submit to final answer + export; 8 tasks in flight)

| run | median | p90 | max | mean turns | mean calls | mean gen. tokens/task | median s/turn |
|---|---|---|---|---|---|---|---|
| gcpu_r1 | 93.9 | 284.5 | 688.7 | 18.2 | 22.7 | 4247 | 2.11 |
| gcpu_r2 | 40.2 | 68.8 | 158.5 | 16.9 | 21.0 | 3441 | 1.95 |
| gcpu_r3 | 42.0 | 91.5 | 249.4 | 18.0 | 22.5 | 3792 | 1.85 |
| gcpu_r4 | 45.5 | 77.3 | 120.3 | 18.2 | 22.6 | 3877 | 1.86 |
| gcpu_r5 | 41.0 | 89.0 | 261.8 | 17.7 | 21.9 | 3718 | 2.00 |
| base_r1 | 39.0 | 90.1 | 160.0 | 14.7 | 18.8 | 3372 | 2.37 |
| base_r2 | 50.7 | 99.2 | 259.6 | 18.4 | 22.8 | 4603 | 2.30 |
| base_r3 | 46.0 | 88.7 | 153.8 | 16.3 | 21.1 | 3636 | 2.32 |
| base_r4 | 41.1 | 82.5 | 171.6 | 17.0 | 21.1 | 3353 | 2.04 |
| base_r5 | 51.8 | 88.0 | 159.0 | 17.9 | 23.2 | 3800 | 2.27 |
| basebj_r1 | 46.3 | 142.5 | 235.1 | 18.9 | 23.1 | 5257 | 2.66 |
| basebj_r2 | 46.9 | 97.6 | 331.6 | 18.9 | 22.9 | 4330 | 2.06 |

### Host CPU (s)

| run | components | total | per task |
|---|---|---|---|
| gcpu_r1 | boot_frozen 0.02, jail_worker 70.79, driver 0.83 | 71.6 | 1.79 |
| gcpu_r2 | boot_frozen 0.00, jail_worker 64.22, driver 0.47 | 64.7 | 1.62 |
| gcpu_r3 | boot_frozen 0.02, jail_worker 69.07, driver 0.46 | 69.5 | 1.74 |
| gcpu_r4 | boot_frozen 0.01, jail_worker 72.52, driver 0.47 | 73.0 | 1.82 |
| gcpu_r5 | boot_frozen 0.01, jail_worker 69.86, driver 0.47 | 70.3 | 1.76 |
| base_r1 | server 172.28, driver 36.48, jails 9.56 | 218.3 | 5.46 |
| base_r2 | server 239.57, driver 61.12, jails 14.48 | 315.2 | 7.88 |
| base_r3 | server 175.08, driver 55.88, jails 11.89 | 242.9 | 6.07 |
| base_r4 | server 182.87, driver 53.01, jails 11.17 | 247.0 | 6.18 |
| base_r5 | server 217.79, driver 73.49, jails 15.73 | 307.0 | 7.68 |
| basebj_r1 | server 254.47, driver 85.02, jails 19.75 | 359.2 | 8.98 |
| basebj_r2 | server 220.67, driver 87.10, jails 17.97 | 325.7 | 8.14 |

### Tool-call placement (top-level agents)

| run | calls | GPU | JAIL | NET | HOSTFS | DEVICE | INVALID | denied | GPU share |
|---|---|---|---|---|---|---|---|---|---|
| gcpu_r1 | 909 | 519 | 365 | 24 | 0 | 0 | 1 | 24 | 57.1% |
| gcpu_r2 | 840 | 534 | 303 | 2 | 0 | 0 | 1 | 2 | 63.6% |
| gcpu_r3 | 900 | 597 | 301 | 1 | 0 | 0 | 1 | 1 | 66.3% |
| gcpu_r4 | 903 | 619 | 284 | 0 | 0 | 0 | 0 | 0 | 68.5% |
| gcpu_r5 | 877 | 580 | 296 | 1 | 0 | 0 | 0 | 1 | 66.1% |
| base_r1 | 751 | 565 | 184 | 0 | 0 | 1 | 1 | 1 | 75.2% |
| base_r2 | 911 | 542 | 336 | 27 | 0 | 0 | 6 | 27 | 59.5% |
| base_r3 | 846 | 569 | 275 | 2 | 0 | 0 | 0 | 2 | 67.3% |
| base_r4 | 843 | 560 | 256 | 26 | 0 | 0 | 1 | 26 | 66.4% |
| base_r5 | 929 | 570 | 358 | 0 | 0 | 0 | 1 | 0 | 61.4% |
| basebj_r1 | 922 | 462 | 460 | 0 | 0 | 0 | 0 | 0 | 50.1% |
| basebj_r2 | 917 | 502 | 414 | 0 | 0 | 0 | 1 | 0 | 54.7% |

#### By tool (gcpu_r1)

| tool | calls | GPU | JAIL | NET | HOSTFS | DEVICE | INVALID |
|---|---|---|---|---|---|---|---|
| bash | 422 | 33 | 365 | 24 | 0 | 0 | 0 |
| read | 228 | 228 | 0 | 0 | 0 | 0 | 0 |
| edit | 105 | 105 | 0 | 0 | 0 | 0 | 0 |
| todowrite | 80 | 80 | 0 | 0 | 0 | 0 | 0 |
| write | 37 | 36 | 0 | 0 | 0 | 0 | 1 |
| list | 28 | 28 | 0 | 0 | 0 | 0 | 0 |
| grep | 7 | 7 | 0 | 0 | 0 | 0 | 0 |
| glob | 2 | 2 | 0 | 0 | 0 | 0 | 0 |

Escalated bash calls (gcpu_r1): 365; first program on the command line: python3 203, grep 40, awk 36, timeout 18, python 9, cat 7, bash 7, find 6, make 4, for 4. GPU shell decline reasons (replayed on the host build): not a GPU builtin 302, cat flag 39, compound statement 9, (other) 5, find predicate 4, unsupported 2, subshell 2, command substitution 2.

### Failures

| run | task | end | turns | cut-offs | denied | changed files | last test output |
|---|---|---|---|---|---|---|---|
| gcpu_r1 | 06_money_rounding_allocation | final answer | 20 | 0 | 0 | 8 | `FAILED (failures=4)` |
| gcpu_r1 | 19_log_summary | context full | 5 | 1 | 0 | 0 | `OK` |
| gcpu_r1 | 31_category_totals | turn limit | 41 | 0 | 0 | 0 | `FAIL: scripts/summarize.sh missing` |
| gcpu_r1 | 35_errors_per_hour | turn limit | 41 | 0 | 0 | 0 | `FAIL: reports/errors_per_hour.tsv missing` |
| gcpu_r1 | 39_normalize_windows_paths | turn limit | 41 | 0 | 0 | 1 | `FAIL: settings.json $.patterns.invoiceId: got "^INV-/d{6}$", expected "^INV-\\d{6}$"` |
| gcpu_r1 | 40_rename_txt_logs | final answer | 8 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| gcpu_r2 | 05_paginator_page_count | final answer | 18 | 0 | 0 | 7 | `FAILED (failures=2)` |
| gcpu_r2 | 06_money_rounding_allocation | final answer | 23 | 0 | 0 | 8 | `OK` |
| gcpu_r2 | 09_calc_python_semantics | turn limit | 41 | 0 | 0 | 7 | `FAILED (failures=4, errors=2)` |
| gcpu_r2 | 25_retry_kwonly_backoff | final answer | 13 | 0 | 0 | 15 | `FAILED (failures=1)` |
| gcpu_r2 | 31_category_totals | turn limit | 41 | 0 | 0 | 1 | `health,6,85.04` |
| gcpu_r2 | 33_clean_users_json | turn limit | 41 | 0 | 0 | 2 | `FAIL: data/clean.json is not valid JSON (Expecting value: line 1 column 1 (char 0)):` |
| gcpu_r3 | 06_money_rounding_allocation | final answer | 16 | 0 | 0 | 8 | `FAILED (failures=1)` |
| gcpu_r3 | 19_log_summary | context full | 5 | 1 | 0 | 0 | `OK` |
| gcpu_r3 | 39_normalize_windows_paths | final answer | 14 | 0 | 0 | 2 | `FAIL: settings.json $.patterns.invoiceId: got "^INV-/d{6}$", expected "^INV-\\d{6}$"` |
| gcpu_r3 | 40_rename_txt_logs | final answer | 8 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| gcpu_r4 | 06_money_rounding_allocation | final answer | 23 | 0 | 0 | 8 | `FAILED (failures=4)` |
| gcpu_r4 | 09_calc_python_semantics | turn limit | 41 | 0 | 0 | 6 | `FAILED (failures=4, errors=2)` |
| gcpu_r4 | 19_log_summary | turn limit | 41 | 0 | 0 | 0 | `OK` |
| gcpu_r4 | 31_category_totals | turn limit | 41 | 0 | 0 | 1 | `,0,0.00` |
| gcpu_r4 | 35_errors_per_hour | turn limit | 41 | 0 | 0 | 0 | `FAIL: reports/errors_per_hour.tsv missing` |
| gcpu_r4 | 39_normalize_windows_paths | turn limit | 41 | 0 | 0 | 1 | `FAIL: settings.json $.app.backupDir: got "-old/backup", expected "C:\\Users\\dev\\project-` |
| gcpu_r4 | 40_rename_txt_logs | final answer | 6 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| gcpu_r5 | 05_paginator_page_count | final answer | 30 | 0 | 0 | 7 | `FAILED (failures=2)` |
| gcpu_r5 | 06_money_rounding_allocation | final answer | 22 | 0 | 0 | 8 | `FAILED (failures=4)` |
| gcpu_r5 | 09_calc_python_semantics | turn limit | 41 | 0 | 0 | 7 | `FAILED (failures=4, errors=2)` |
| gcpu_r5 | 19_log_summary | turn limit | 41 | 0 | 0 | 0 | `OK` |
| gcpu_r5 | 35_errors_per_hour | context full | 21 | 0 | 0 | 0 | `FAIL: reports/errors_per_hour.tsv missing` |
| base_r1 | 05_paginator_page_count | final answer | 20 | 0 | 0 | 6 | `FAILED (failures=1)` |
| base_r1 | 09_calc_python_semantics | context full | 25 | 0 | 0 | 6 | `FAILED (failures=4, errors=2)` |
| base_r1 | 19_log_summary | context full | 5 | 1 | 0 | 0 | `OK` |
| base_r1 | 40_rename_txt_logs | final answer | 13 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| base_r2 | 05_paginator_page_count | turn limit | 41 | 0 | 0 | 7 | `FAILED (failures=2)` |
| base_r2 | 06_money_rounding_allocation | final answer | 23 | 0 | 0 | 8 | `FAILED (failures=4)` |
| base_r2 | 28_makefile_fixes | turn limit | 41 | 0 | 0 | 3 | `FAIL: make test did not run the tests: make: 'test' is up to date.` |
| base_r2 | 31_category_totals | turn limit | 41 | 0 | 0 | 0 | `FAIL: scripts/summarize.sh missing` |
| base_r2 | 39_normalize_windows_paths | context full | 27 | 1 | 0 | 1 | `FAIL: settings.json $.app.logDir: got ".\\logs", expected "logs"` |
| base_r3 | 05_paginator_page_count | final answer | 13 | 0 | 0 | 6 | `FAILED (failures=2)` |
| base_r3 | 09_calc_python_semantics | turn limit | 41 | 0 | 0 | 8 | `FAILED (failures=4, errors=1)` |
| base_r4 | 05_paginator_page_count | final answer | 17 | 0 | 0 | 6 | `FAILED (failures=2)` |
| base_r4 | 06_money_rounding_allocation | turn limit | 41 | 0 | 0 | 6 | `FAILED (failures=1)` |
| base_r4 | 14_fetch_retry | turn limit | 41 | 0 | 26 | 12 | `OK` |
| base_r4 | 19_log_summary | context full | 5 | 1 | 0 | 0 | `OK` |
| base_r4 | 39_normalize_windows_paths | turn limit | 41 | 0 | 0 | 2 | `FAIL: settings.json $.app.root: got "C:\\Users\\dev\\project", expected "."` |
| base_r4 | 40_rename_txt_logs | turn limit | 41 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| base_r5 | 05_paginator_page_count | turn limit | 41 | 0 | 0 | 6 | `FAILED (failures=5)` |
| base_r5 | 18_config_include | final answer | 21 | 0 | 0 | 11 | `FAILED (errors=1)` |
| base_r5 | 25_retry_kwonly_backoff | final answer | 13 | 0 | 0 | 15 | `FAILED (failures=1)` |
| base_r5 | 28_makefile_fixes | turn limit | 41 | 0 | 0 | 3 | `FAIL: make test did not run the tests: make: 'test' is up to date.` |
| base_r5 | 31_category_totals | context full | 35 | 1 | 0 | 0 | `FAIL: scripts/summarize.sh missing` |
| base_r5 | 33_clean_users_json | turn limit | 41 | 0 | 0 | 0 | `FAIL: data/clean.json missing` |
| basebj_r1 | 05_paginator_page_count | turn limit | 41 | 0 | 0 | 3 | `FAILED (failures=5)` |
| basebj_r1 | 06_money_rounding_allocation | final answer | 20 | 0 | 0 | 8 | `FAILED (failures=4)` |
| basebj_r1 | 09_calc_python_semantics | turn limit | 41 | 0 | 0 | 6 | `FAILED (failures=4, errors=2)` |
| basebj_r1 | 35_errors_per_hour | context full | 30 | 1 | 0 | 1 | `2024-03-01 04:00	0` |
| basebj_r1 | 39_normalize_windows_paths | turn limit | 41 | 0 | 0 | 1 | `FAIL: settings.json $.app.backupDir: got "C:/Users/dev/project-old/backup", expected "C:\\` |
| basebj_r1 | 40_rename_txt_logs | final answer | 9 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| basebj_r2 | 06_money_rounding_allocation | final answer | 19 | 0 | 0 | 8 | `FAILED (failures=4)` |
| basebj_r2 | 15_lru_ttl | context full | 37 | 1 | 0 | 11 | `FAILED (failures=2)` |
| basebj_r2 | 31_category_totals | turn limit | 41 | 0 | 0 | 1 | `health,6,85.04` |
| basebj_r2 | 40_rename_txt_logs | turn limit | 41 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
