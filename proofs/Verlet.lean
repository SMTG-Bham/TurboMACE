/- A pair omitted at list construction has distance at least cutoff + skin.
   For a fixed periodic image, the reverse triangle inequality bounds its
   contraction by the sum of the two endpoint motions. Distances are exact
   rationals here. The floating-point motion test needs its own margin. -/
namespace Verlet

theorem omitted (cutoff skin old now left right : Rat)
    (outside : cutoff + skin ≤ old)
    (motion : old ≤ now + left + right)
    (hl : 2 * left < skin) (hr : 2 * right < skin) :
    cutoff < now := by
  grind

end Verlet
