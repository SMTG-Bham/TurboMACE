/- Indexing in the 128-channel CUDA convolution. Channel grouping changes
   the worker, and edge grouping changes when an atomic sum is updated. -/
namespace DenseSchedule

-- The four 32-channel slabs and the two paired slabs reach each channel
-- exactly once. The second channel in a lane is 32 columns away.
theorem paired (c : Nat) (hc : c < 128) :
    c / 64 < 2 ∧ c / 32 % 2 < 2 ∧ c % 32 < 32 ∧
    c = c / 64 * 64 + c % 32 + 32 * (c / 32 % 2) ∧
    ∀ s l k : Nat, s < 2 → l < 32 → k < 2 →
      c = s * 64 + l + 32 * k → s = c / 64 ∧ l = c % 32 ∧ k = c / 32 % 2 := by
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro s l k hs hl hk h
  omega

-- A channel slab can also be the second grid coordinate. Each of the
-- four warps in a block gets a distinct row and the slab selects its group.
theorem slab (row group : Nat) (hg : group < 4) :
    let wid := (row / 4 * 4 + row % 4) * 4 + group
    wid / 4 = row ∧ wid % 4 = group := by
  dsimp
  omega

-- Each of four strided walks interleaves two of the old eight walks.
-- The same absolute edge is tested for the cutoff and the end of the row.
theorem chunks (e : Nat) :
    e % 4 + 4 * (e / 4) = e ∧
    e % 8 = e % 4 + 4 * (e / 4 % 2) ∧
    e / 8 = e / 4 / 2 := by
  omega

-- Interleave per-edge contributions, including zero for a missing member
-- of the last pair. Only the addition order changes over an exact ring.
def partialSum {R : Type} [Zero R] [Add R] (a : Nat → R) : Nat → R
  | 0 => 0
  | n + 1 => partialSum a n + a n

theorem interleave {R : Type} [Lean.Grind.CommRing R] (a b : Nat → R) (n : Nat) :
    partialSum (fun i => a i + b i) n = partialSum a n + partialSum b n := by
  induction n with
  | zero => simp only [partialSum]; grind
  | succ n ih =>
    simp only [partialSum, ih]
    grind

end DenseSchedule
