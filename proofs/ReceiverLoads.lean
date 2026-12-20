/- In a staged CUDA receiver, k identifies a float4 and lane the
   component within it. Each row has 16 fp32 harmonics. -/
namespace ReceiverLoads

theorem load (nb i h edge : Nat) (hi : i < nb) (hh : h < 16) :
    let k := 4 * i + h / 4
    let lane := h % 4
    k < 4 * nb ∧ lane < 4 ∧ k / 4 = i ∧
    4 * k + lane = 16 * i + h ∧
    4 * (edge * 4 + k % 4) + lane = 16 * edge + h ∧
    ∀ v r : Nat, r < 4 → 4 * v + r = 16 * i + h → v = k ∧ r = lane := by
  dsimp
  refine ⟨by omega, by omega, by omega, by omega, by omega, ?_⟩
  intro v r hr he
  omega

-- No tail record in the stage can read beyond its last edge.
theorem bounds (nb k lane : Nat) (hn : nb ≤ 32) (hk : k < 4 * nb) (hl : lane < 4) :
    k < 128 ∧ k / 4 < nb ∧ 4 * k + lane < 16 * nb := by
  omega

-- The RB=8 ring before sy has 2*8 edge IDs and 2*8*17*4 floats.
theorem alignment (edge k : Nat) :
    (8 * 2 * 8 + 4 * 2 * 8 * 17 * 4 + 16 * k) % 16 = 0 ∧
    (4 * (edge * 16 + 4 * k)) % 16 = 0 := by
  omega

end ReceiverLoads
