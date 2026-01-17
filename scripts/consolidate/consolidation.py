# scripts/consolidate/consolidation.py
from consolidation.modules.logger import log, run_step, save_run_summary
from consolidation.modules.audit import run_pre_audit
from consolidation.modules.pools import (
    gather_diverse_pools,
    resolve_label_collisions,
    validate_pools,
)
from consolidation.modules.augment import augment_to_two_masters
from consolidation.modules.reporting import generate_reports


def main():
    run = {"steps": [], "outputs": [], "inputs": []}
    log("=== RESEARCH WORKFLOW INITIATED ===")
    run_step(run, "pre_audit", lambda r: run_pre_audit(r))

    fv, fs, bv, bs, raw_counts = run_step(
        run, "ingest_pools", lambda r: gather_diverse_pools(r)
    )

    run_step(
        run, "resolve_collisions", lambda r: resolve_label_collisions(fv, fs, bv, bs, r)
    )
    run_step(run, "validate_pools", lambda r: validate_pools(fv, fs, bv, bs, r))

    fv_list, fs_list = list(fv), list(fs)
    bv_list, bs_list = list(bv), list(bs)

    run_step(
        run,
        "augment_frontend_backend",
        lambda r: augment_to_two_masters(
            fv_list, fs_list, bv_list, bs_list, raw_counts, r
        ),
    )

    run_step(run, "reporting", lambda r: generate_reports(raw_counts, r))
    save_run_summary(run)
    log("=== WORKFLOW COMPLETE ===")


if __name__ == "__main__":
    main()
