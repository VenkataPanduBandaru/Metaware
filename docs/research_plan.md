# Research plan: predicting brain network activation from eye tracking

## Hypothesis
Each brain network's activity can be written as an equation of eye-tracking (ET)
metrics alone.

Working model, fitted per network A (all signals per TR, ET HRF-convolved):

    Network_A(t) = sum_k beta_A,k * ET_k(t) + sum_{j != A} gamma_A,j * Network_j(t) + confounds(t) + e(t)

Final goal: an equation for every network in terms of ET metrics only.

## Refined framing: the eye as a network node
The eye is an expression of brain state. Treat eye behaviour as one more node in the
network-of-networks, observed through behaviour instead of BOLD.

    X(t) = [Network_1 ... Network_13, ET_1 ... ET_m]   (ET HRF-convolved to match BOLD timing)

Model every node given all the others (nodewise regression). For Gaussian data this is
the inverse covariance (precision) matrix of X, and the partial correlation

    rho(ET_k, Network_A | all other nodes)

is the direct eye-to-network-A link beyond what the other networks explain. The same
joint model gives both directions: eye given brain state, and networks given eye
(the reduced form below).

Expectations and cautions:
- "Strongly correlated with all networks" in raw Pearson is mostly shared global
  signal / arousal. Conditioning on the other networks removes that and should show
  network-specific links (oculomotor -> DAN/FEF, visual input -> visual cortex,
  pupil/arousal -> salience/cingulo-opercular, blinks -> DMN).
- 13 networks + ~14 ET metrics on 921 strongly autocorrelated TRs: use regularised
  estimates (Ledoit-Wolf shrinkage or graphical lasso) and blocked validation.
- Optionally compress ET metrics into a few eye components (PCA) so the eye is one or
  a few nodes rather than 14.
- Stimulus features (brightness, motion, cuts) can enter as extra nodes or be
  regressed out first, since the movie drives both eye and brain.

## How the two forms connect
Stack all networks into a vector N and all ET metrics into E:

    N = B*E + G*N + C*S + e      (G has zeros on the diagonal; S = stimulus confounds)

Solving for N gives the ET-only form:

    N = (I - G)^-1 * B * E + (I - G)^-1 * (C*S + e)

So the per-network equations that include other networks (structural form) can be
converted into ET-only equations (reduced form), provided (I - G) is invertible.

Notes:
- Networks are strongly inter-correlated (shared global signal). In the structural
  form, G can absorb most of the variance and make the ET coefficients B look tiny,
  and fitting each equation separately gives biased G. The structural form is
  useful for interpretation ("what does ET explain beyond other networks?").
- The reduced form (Network_A = f(ET) directly) can also be fitted directly and is
  what matters for prediction.
- Use time lags (FIR) or the canonical HRF, ridge regularisation, and blocked
  cross-validation (e.g. train on one movie run, test on another, or across subjects).

## Agreed points (keep in mind from now on)
- The Dorsal Attention Network (DAN) is the top-down attention / oculomotor network
  (FEF, IPS/SPL: LIP, VIP, 7A, 7P, IPS1; often MT+). Correlating ET with DAN is
  well motivated.
- Best ET metrics for DAN: saccade rate, saccade amplitude, saccade peak velocity,
  fixation count/duration, gaze dispersion, scanpath length. Pupil is mostly
  arousal and is confounded by screen brightness during the movie.
- Visual cortex must be included:
  1. as its own prediction target (eye movements and blinks drive V1/V2/MT directly);
  2. as a control: test whether ET explains DAN beyond visual cortex.
- The movie drives both eyes and brain. Add per-TR stimulus confounds (frame
  brightness, motion energy, scene cuts) from the HCP movie clips.

## Resolved
- FEF moved from Cingulo-Opercular to Dorsal Attention (DAN now 36 parcels).
- MOV1 alignment: first 921 BOLD TRs are MOVIE1 (high confidence: run lengths
  921/918/915/901 sum to 3655, and run seams are visible at TRs 921/1839/2754).

## First partial-correlation result (subject 100610, MOV1, Ledoit-Wolf)
- All eye-network partial correlations are weak (|r| <= 0.21). No ET metric has a top
  link to Dorsal Attention.
- Strongest: gaze_y_mean-Primary Visual 0.21, sacc_vel_mean-Secondary Visual 0.18,
  sacc_vel_mean-Auditory 0.16. Several raw Pearson links (0.35-0.39) shrink to ~0.15
  after conditioning, i.e. much of the raw correlation was shared across networks.
- Not yet tested against a null (autocorrelated data inflates chance correlations).

## Open issues
- Network mapping choices still to decide: V6/V6A/V7/V3A/V3B and MT/MST are in Secondary
  Visual here but DAN in Yeo-7 / Gordon; PEF and 6a (Premotor) and SCEF
  (Cingulo-Opercular) are oculomotor and arguably DAN; duplicate key 10r in the map
  (Default Mode and Orbito-Affective, the latter wins).
- data/fMRI/104416 actually contains subject 100610 data.
- pupil_mean_blink_weighted: sign-weighted rolling correlation is positive largely by
  construction; validate with a null (random sign series) and z-score pupil first.
- ET features to add: saccade amplitude, scanpath length / gaze velocity.
