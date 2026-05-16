"""
Driver Familiarity Features — Adaptive Spatial KDE with Temporal Decay
=======================================================================

The Problem
-----------
A recurring challenge in last-mile delivery prediction is that the same
address can be easy for one driver and hard for another.  A driver who has
delivered to a neighbourhood dozens of times knows the building layout, the
parking quirks, the best entrance — knowledge that never appears in any
structured data field.  Standard rolling features (e.g. the 30-day failure
rate for a route) capture *route-level* history but are blind to this
individual spatial familiarity: two drivers on the same route on the same day
will receive identical rolling features, even if one has years of local
experience and the other is new.

The core hypothesis here is:
    A driver who has historically visited stops near the current stop is more
    likely to succeed, and this effect decays with both distance and time.

The Solution
------------
For each stop we ask: "How much of this driver's past work has taken place
near this location, recently?"  The answer is a weighted sum — a kernel
density estimate — over the driver's historical stops, where each past stop
contributes a weight that shrinks with:

  1. Spatial distance  — via a Gaussian kernel centred on the query stop.
     Stops that are close contribute nearly their full weight; stops beyond
     the bandwidth cap contribute nothing at all.

  2. Temporal distance — via exponential decay exp(-λ × days_ago).
     Recent experience counts more than distant memory.  The decay rate λ is
     calibrated so that a stop made `d` days ago retains only 5% of its
     original weight, directly analogous to a hard rolling window of d days.

Score Computation
-----------------
Let q be the query stop (the stop we are computing features for), and let
H = {s_1, s_2, ..., s_n} be the set of historical stops by the same driver
within the spatial cap and the lookback window.  For each s_i define:

  d_i   — haversine distance (in radians) from s_i to q
  t_i   — number of days between s_i and q  (t_i > 0, no leakage)
  y_i   — binary outcome at s_i  (1 = failed delivery, 0 = success)
  h     — adaptive bandwidth (in radians), derived from the k-th nearest
           neighbour distance within H (see Adaptive Bandwidth below)
  λ     — exponential decay rate, one per equivalent-day window

Each historical stop contributes a combined weight:

    weight_i = K(d_i, h) × w(t_i)

where the two factors are:

  Spatial kernel (Gaussian):
      K(d, h) = exp( -0.5 × (d / h)² )

      Equals 1.0 when d = 0 (stop at the exact same location) and decays
      smoothly to near-zero as distance grows beyond the bandwidth h.
      No stop beyond the cap radius is included in H at all — the cap is
      applied as a hard filter before the kernel is evaluated.

  Temporal decay (exponential):
      w(t) = exp( -λ × t )

      Equals 1.0 for a stop made today and decays toward zero with age.
      λ is chosen so that a stop made exactly `equivalent_days` days ago
      retains THRESHOLD_PCT of its weight:

          exp(-λ × equivalent_days) = THRESHOLD_PCT
          λ = -ln(THRESHOLD_PCT) / equivalent_days

      For example, with equivalent_days=30 and THRESHOLD_PCT=0.05:
          λ ≈ 0.0999  →  a stop 30 days ago keeps 5% of its weight,
                          a stop 7 days ago keeps ~50%, today keeps 100%.

The two output features are then:

    familiarity_volume = Σ_i  K(d_i, h) × w(t_i)

        Measures the total weighted local experience of the driver near q.
        Zero when H is empty; larger values indicate richer local history.

    familiarity_rate   = Σ_i [ K(d_i, h) × w(t_i) × y_i ]  /  volume

        The weighted average historical failure rate in the neighbourhood.
        Intuitively: "when this driver has been here before, how often did
        they fail?"  NaN when volume = 0 (no local history to learn from).

This produces two features per (equivalent_days, k) combination:

  fam_score_{d}d_{k}nn_volume
      The total weighted mass of nearby historical stops.  Zero means the
      driver has never worked in this area (within the lookback window and
      spatial cap).  A large value signals rich local experience.

  fam_score_{d}d_{k}nn_rate
      The failure-rate analog: the weighted average outcome (ifFailed_dlvry)
      across those same historical stops.  This captures not just whether the
      driver has been here, but *how well* they did.  NaN when volume is zero
      (i.e. no local history) — imputed downstream by splits.py using the
      global training-set fail rate.

Adaptive Bandwidth
------------------
Rather than a fixed spatial kernel width, the bandwidth adapts per stop using
k-nearest-neighbour logic on the driver's own history.  The bandwidth is set
to the distance to the k-th nearest historical stop (within the hard cap).
This means:

  - In dense areas (many historical stops nearby) the kernel is tight,
    capturing fine-grained familiarity.
  - In sparse areas (few past stops) the kernel widens to the cap, giving
    a broader but honest estimate.
  - If fewer than k historical stops exist within the cap, the cap itself
    is used as the bandwidth rather than extrapolating further.
  - If zero historical stops exist within the cap, volume is set to 0 and
    rate is left NaN.

The cap (BANDWIDTH_CAP_KM) serves a dual purpose: it is both the maximum
allowed bandwidth and the hard radius beyond which no historical stop is
considered at all, regardless of k.

Pipeline
--------
The data flows through four modules in this package:

  config.py                — All tunable constants (bandwidth cap, history
                             window, k values, equivalent-day windows,
                             threshold percentage, column names).  Nothing
                             is hardcoded anywhere else.

  kde_utils.py             — Pure mathematical functions: haversine distance,
                             adaptive bandwidth selection, Gaussian kernel
                             evaluation, and compute_lambdas() which converts
                             equivalent-day windows into decay rates λ.

  familiarity_features.py  — Core feature engineering.  Groups the input
                             DataFrame by (driver, date), builds one BallTree
                             per group on the driver's historical coordinates,
                             issues a single batch spatial query per group,
                             and reuses the candidate set across all (λ, k)
                             combinations for efficiency.

  driver_familiarity_main.py
                           — Orchestration entry point.  Reads config, calls
                             compute_lambdas() exactly once, logs the active
                             λ values, and drives familiarity_features.
                             Accepts a ``deduplicate`` toggle: when True,
                             temporal near-duplicates (same address, same
                             outcome, within 1-minute window) are collapsed
                             via ``dedup_temporal_duplicates`` before the
                             KDE history is built, preventing the same
                             physical stop from inflating weighted sums.
                             Features are written back to all original rows —
                             dropped duplicates inherit from their
                             address-matched representative.

Downstream integration is in src/modeling/splits.py: the _impute_features_from_train
function fills NaN rate values (zero-history stops) with the training-set
global fail rate, consistent with how other rate features are imputed.
"""
