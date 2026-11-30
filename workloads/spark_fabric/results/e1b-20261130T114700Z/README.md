# E1b request 009: rejected before execution

The coordinator rejected this request because the scalar hand-written
GEMMs in request 008 hide launch and dispatch effects. No interference
measurement ran. Replace projections in B1/B2/D with cuBLAS before
resubmission; retain request 008 as hand-written-kernel evidence.
