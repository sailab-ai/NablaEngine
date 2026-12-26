# Contact refresh (`DK_CONTACT_REFRESH`)

A simplified-physics switch of the forest engine: the collision (broad and narrow phase) runs only every k-th substep,
and the substeps in between reuse the last refresh's contacts with their distances updated from the current poses.
Off by default (`k = 1`: the generated source is byte-identical to a build without the switch).

This page is the specification shared by the CUDA engine (`src/nablaengine/forest_engine/contact_refresh.py`) and
other ports of the engine.

## Forward

Substeps are numbered `s = 0 .. nsub - 1` within each control step (each forward call).

- **Refresh substeps**: `s % k == 0` (always substep 0 of a control step). The collision runs as in the default
  build. For every contact `c` with pair `(g1, g2)`, distance `d`, position `pos` and frame `fr` (row 0: the normal
  `n`, pointing from geom 1 to geom 2), the two witness points
  `a1 = pos - d n / 2` (on geom 1) and `a2 = pos + d n / 2` (on geom 2)
  are stored in the geoms' local frames: `l_i = R_i^T (a_i - x_i)`, with `x_i`, `R_i` the geom's world position and
  rotation at this substep.
- **Frozen substeps**: the others. No broad or narrow phase. The contact table is the last refresh's: the same
  contacts in the same order, with the same pairs, slots, condim, friction and frame `fr`. Each contact's distance and
  position are re-evaluated from the current geom poses along the kept normal:

      a_i = x_i + R_i l_i
      d   = n . (a2 - a1)
      pos = (a1 + a2) / 2

- Everything else is unchanged: the contact Jacobians (at the new `pos`, with the kept frame), the constraint rows
  (impedance and reference acceleration from the new `d`), the Newton solve and its warm start, the integrator.

Consequences:

- A pair that comes into contact between two refreshes is not seen until the next refresh. A geom approaching at
  normal speed `v` can penetrate up to about `v (k - 1) h` before it is (`h` the substep).
- A contact whose re-evaluated distance becomes positive stays in the table; its rows' reference acceleration then
  pulls less and the row usually leaves the quadratic zone.
- Sliding moves the witness points with their geoms, so a frozen contact's position drifts with the sliding body
  rather than staying at the closest point.

## Adjoint

Exact for the forward above. On a frozen substep the geometry VJP is that of the three formulas, with
`x_i, R_i` the variables: for cotangents `(d_bar, pos_bar)`,

    x_bar_2 =  d_bar n + pos_bar / 2        t_bar_2 = y_2 x x_bar_2      (y_i = R_i l_i)
    x_bar_1 = -d_bar n + pos_bar / 2        t_bar_1 = y_1 x x_bar_1

(`t_bar`: the cotangent of the geom's world-frame rotation). The cotangents of the kept quantities are accumulated
per contact over the frozen substeps of a refresh interval:

    l_bar_i  += R_i^T x_bar_i
    fr_bar   += the frame's cotangent from the rows (Jacobians, pyramid directions)
    n_bar    += d_bar (a2 - a1)

and at the refresh substep they are carried through `l_i = R_i^T (pos -+ d n / 2 - x_i)` and the kept frame into the
collision's own VJP: with `w_i = R_i l_bar_i` and `v_i = a_i - x_i`,

    pos_bar += w_1 + w_2
    d_bar   += n . (w_2 - w_1) / 2
    n_bar   += d (w_2 - w_1) / 2,   fr_bar += the accumulated frame cotangent
    x_bar_i -= w_i,                 t_bar_i += w_i x v_i

The tape records, for each frozen substep, a one-word marker and per contact `l_1`, `l_2` and the frame
(15 words; `forest_engine.tape` field `cfz`).

## Scope

Forest engine; split forward (default), latency mode and fused forward (`DK_FOREST_FUSED=1`), forward-only rollouts.
Refused: terrain builds, deferred convex pairs (mesh pairs, `DK_DEFER_BOX`), noslip, more than 64 dofs, the contact
output's VJP (`contact_grad`) (`docs/compatibility.md`). On Metal the build is allowed but not verified: the refresh
edits are in the CUDA source that the Metal backend translates (the translation was checked on the Microduck), and no
run on an Apple GPU has compared it.

## Verification

`scripts/forest/contact_refresh_check.py` compares the engine with a float64 MuJoCo C implementation of the same
semantics (mj_step's pipeline with mj_collision on refresh substeps only and the frozen contacts' distance and position
rewritten as above; with `k = 1` it reproduces mj_step bitwise):

- `fwd`: one control step, engine at `k` against the reference at `k`, and both against `k = 1`;
- `fd`: the engine's VJP against central differences of the reference at `k`;
- `fixture`: states and outputs for other ports.
