/- An exact radial group's last matrix is viewed as a list of columns.
   Each column is applied independently to the hidden state and its
   distance derivative. Earlier groups occupy the first 'before.length'
   slots of the shared radial vector. -/
namespace RadialPrefix

variable {R : Type} [Zero R] [Add R] [Mul R]

def dot (x w : List R) : R :=
  (x.zipWith (· * ·) w).foldl (· + ·) 0

def project (x dx : List R) (columns : List (List R)) : List (R × R) :=
  columns.map fun w => (dot x w, dot dx w)

theorem projectPrefix (before : List (R × R)) (x dx : List R)
    (columns : List (List R)) (keep : Nat) :
    before ++ project x dx (columns.take keep) =
      (before ++ project x dx columns).take (before.length + keep) := by
  simp [project, List.take_append, List.take_of_length_le (show before.length ≤ before.length + keep by omega)]

-- The bound is checked for every remaining convolution instruction.
-- The instruction may read an earlier group, or overlap another reader.
theorem channel (before : List (R × R)) (x dx : List R)
    (columns : List (List R)) (keep offset width lane : Nat)
    (reader : offset + width ≤ before.length + keep) (active : lane < width) :
    (before ++ project x dx (columns.take keep))[offset + lane]? =
      (before ++ project x dx columns)[offset + lane]? := by
  rw [projectPrefix, List.getElem?_take]
  simp [show offset + lane < before.length + keep by omega]

end RadialPrefix
