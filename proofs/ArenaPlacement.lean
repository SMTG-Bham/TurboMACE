/- Placement of buffers with fixed lifetimes in one block of memory
   (cpp/src/arena_plan.hpp): any order is valid, none can need less
   than the buffers that are alive at one time, and the results are those
   of buffers with memory of their own. -/
namespace ArenaPlacement

-- A buffer is alive from step lo to step hi, both included.
structure Buffer where
  size : Nat
  lo : Nat
  hi : Nat

structure Placed extends Buffer where
  off : Nat

def together (a b : Buffer) : Bool := decide (a.lo ≤ b.hi) && decide (b.lo ≤ a.hi)

theorem together_comm (a b : Buffer) : together a b = together b a := by
  simp [together, Bool.and_comm]

-- The ranges do not share a byte.
def Apart (a b : Placed) : Prop := a.off + a.size ≤ b.off ∨ b.off + b.size ≤ a.off

theorem Apart.symm {a b : Placed} (h : Apart a b) : Apart b a := Or.symm h

/-! ### First fit -/

-- The search over the occupied ranges (begin, end), which are sorted by begin.
def scan (size : Nat) : Nat → List (Nat × Nat) → Nat
  | off, [] => off
  | off, (b, e) :: rest => if off + size ≤ b then off else scan size (max off e) rest

theorem le_scan (size off : Nat) (busy : List (Nat × Nat)) : off ≤ scan size off busy := by
  induction busy generalizing off with
  | nil => exact Nat.le_refl _
  | cons r rest ih =>
    unfold scan
    split
    · exact Nat.le_refl _
    · exact Nat.le_trans (Nat.le_max_left _ _) (ih _)

-- The range found shares no byte with any occupied one.
theorem scan_free (size off : Nat) (busy : List (Nat × Nat))
    (sorted : busy.Pairwise fun a b => a.1 ≤ b.1) :
    ∀ r ∈ busy, scan size off busy + size ≤ r.1 ∨ r.2 ≤ scan size off busy := by
  induction busy generalizing off with
  | nil => simp
  | cons r rest ih =>
    rw [List.pairwise_cons] at sorted
    intro q hq
    unfold scan
    split
    · rename_i fits
      left
      rcases List.mem_cons.mp hq with rfl | hq
      · exact fits
      · exact Nat.le_trans fits (sorted.1 q hq)
    · rcases List.mem_cons.mp hq with rfl | hq
      · right
        exact Nat.le_trans (Nat.le_max_right _ _) (le_scan _ _ _)
      · exact ih _ sorted.2 q hq

def busy (placed : List Placed) (b : Buffer) : List (Nat × Nat) :=
  ((placed.filter fun p => together p.toBuffer b).map fun p => (p.off, p.off + p.size)).mergeSort
    fun x y => decide (x.1 ≤ y.1)

def add (placed : List Placed) (b : Buffer) : List Placed :=
  { b with off := scan b.size 0 (busy placed b) } :: placed

-- Buffers placed one after another in the order given.
def place (buffers : List Buffer) : List Placed := buffers.foldl add []

def Valid (placed : List Placed) : Prop :=
  placed.Pairwise fun a b => together a.toBuffer b.toBuffer = true → Apart a b

theorem add_valid {placed : List Placed} (h : Valid placed) (b : Buffer) :
    Valid (add placed b) := by
  refine List.pairwise_cons.mpr ⟨fun p hp alive => ?_, h⟩
  have sorted := List.sorted_mergeSort (le := fun x y : Nat × Nat => decide (x.1 ≤ y.1))
    (fun a b c h k => decide_eq_true (Nat.le_trans (of_decide_eq_true h) (of_decide_eq_true k)))
    (fun a b => by simpa using Nat.le_total a.1 b.1)
    ((placed.filter fun p => together p.toBuffer b).map fun p => (p.off, p.off + p.size))
  have free := scan_free b.size 0 (busy placed b)
    (sorted.imp fun h => of_decide_eq_true h) (p.off, p.off + p.size)
  refine free (List.mem_mergeSort.mpr (List.mem_map.mpr ⟨p, List.mem_filter.mpr ⟨hp, ?_⟩, rfl⟩))
  rw [together_comm]
  exact alive

-- Buffers that are alive together never overlap, whatever the order.
theorem place_valid (buffers : List Buffer) : Valid (place buffers) := by
  suffices h : ∀ placed, Valid placed → Valid (buffers.foldl add placed) from
    h [] List.Pairwise.nil
  induction buffers with
  | nil => exact fun _ h => h
  | cons b rest ih => exact fun placed h => ih _ (add_valid h b)

/-! ### The least memory -/

def total (placed : List Placed) : Nat := (placed.map (·.size)).sum

theorem total_split (p : Placed → Bool) (l : List Placed) :
    total l = total (l.filter p) + total (l.filter fun a => !p a) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    unfold total at *
    cases h : p a <;> simp [h, ih] <;> omega

-- Ranges that share no byte and lie in [lo, hi) are no longer than it.
theorem total_le (l : List Placed) (lo hi : Nat) (order : lo ≤ hi)
    (apart : l.Pairwise Apart) (inside : ∀ a ∈ l, lo ≤ a.off ∧ a.off + a.size ≤ hi) :
    total l ≤ hi - lo := by
  match l with
  | [] => exact Nat.zero_le _
  | a :: l =>
    have ha := inside a (by simp)
    rw [List.pairwise_cons] at apart
    let left : Placed → Bool := fun b => decide (b.off + b.size ≤ a.off)
    have h1 := total_le (l.filter left) lo a.off ha.1 (apart.2.filter _) fun b hb => by
      have hb := List.mem_filter.mp hb
      exact ⟨(inside b (by simp [hb.1])).1, of_decide_eq_true hb.2⟩
    have h2 := total_le (l.filter fun b => !left b) (a.off + a.size) hi ha.2
      (apart.2.filter _) fun b hb => by
      have hb := List.mem_filter.mp hb
      have far : ¬ b.off + b.size ≤ a.off := by simpa [left] using hb.2
      exact ⟨(apart.1 b hb.1).resolve_right far, (inside b (by simp [hb.1])).2⟩
    have h3 := total_split left l
    have h4 : total (a :: l) = a.size + total l := by simp [total]
    omega
termination_by l.length
decreasing_by
  all_goals exact Nat.lt_succ_of_le (List.length_filter_le _ _)

-- The buffers alive at one time are alive together, so their sizes add up.
theorem peak_le (placed : List Placed) (valid : Valid placed) (time arena : Nat)
    (inside : ∀ a ∈ placed, a.off + a.size ≤ arena) :
    total (placed.filter fun a => decide (a.lo ≤ time) && decide (time ≤ a.hi)) ≤ arena := by
  refine total_le _ 0 arena (Nat.zero_le _) ?_ fun a ha =>
    ⟨Nat.zero_le _, inside a (List.mem_filter.mp ha).1⟩
  refine List.Pairwise.imp_of_mem ?_ (valid.filter _)
  intro a b ha hb apart
  have ha := (List.mem_filter.mp ha).2
  have hb := (List.mem_filter.mp hb).2
  simp only [Bool.and_eq_true, decide_eq_true_eq] at ha hb
  exact apart (by simp [together]; omega)

/-! ### The results -/

-- What the buffers hold: the value of each buffer at each place in it.
abbrev Contents (n : Nat) (V : Type) := Fin n → Nat → V

-- One step: the places that it reads and writes, and what it writes, which depends on nothing but what it reads.
structure Step (n : Nat) (V : Type) where
  reads : Fin n → Nat → Bool
  writes : Fin n → Nat → Bool
  value : Contents n V → Contents n V
  only : ∀ c d : Contents n V, (∀ b i, reads b i = true → c b i = d b i) → value c = value d

-- The steps where every buffer has memory of its own.
def run {n : Nat} {V : Type} (steps : Nat → Step n V) (start : Contents n V) : Nat → Contents n V
  | 0 => start
  | t + 1 => fun b i =>
    if (steps t).writes b i then (steps t).value (run steps start t) b i else run steps start t b i

-- What the buffers hold in the arena.
def view (placed : List Placed) {V : Type} (arena : Nat → V) : Contents placed.length V :=
  fun b i => arena (placed[b].off + i)

-- One step in the arena: it writes its places, and every other address keeps its value.
def RunsIn (placed : List Placed) {V : Type} (s : Step placed.length V) (arena after : Nat → V) : Prop :=
  (∀ b i, s.writes b i = true → after (placed[b].off + i) = s.value (view placed arena) b i) ∧
    ∀ a, (∀ b i, s.writes b i = true → placed[b].off + i ≠ a) → after a = arena a

-- A step writes only into buffers that are alive, and reads only what an earlier step wrote into a buffer that is still
-- alive. A workspace that a step fills anew, with nothing kept, therefore counts as another buffer from there on: the
-- basis products of the first convolution are one in the forward and one in the backward (COp::arena_work).
structure Scheduled (placed : List Placed) {V : Type} (steps : Nat → Step placed.length V) : Prop where
  writes : ∀ t b i, (steps t).writes b i = true → placed[b].lo ≤ t ∧ t ≤ placed[b].hi ∧ i < placed[b].size
  reads : ∀ t b i, (steps t).reads b i = true → t ≤ placed[b].hi ∧ ∃ s, s < t ∧ (steps s).writes b i = true

theorem Valid.apart {placed : List Placed} (valid : Valid placed) {a b : Fin placed.length} (ne : a ≠ b)
    (alive : together placed[a].toBuffer placed[b].toBuffer = true) : Apart placed[a] placed[b] := by
  have h := List.pairwise_iff_getElem.mp valid
  rcases Nat.lt_or_gt_of_ne (fun e => ne (Fin.ext e)) with lt | gt
  · exact h a.1 b.1 a.2 b.2 lt alive
  · exact (h b.1 a.1 b.2 a.2 gt (by rw [together_comm]; exact alive)).symm

-- As long as a buffer is alive, the arena holds in it what the buffer would hold in memory of its own. So every step
-- reads the same values, and the results are the same bits, whatever the order of the placement.
theorem arena_eq {placed : List Placed} (valid : Valid placed) {V : Type} {steps : Nat → Step placed.length V}
    (scheduled : Scheduled placed steps) (start : Contents placed.length V) (arena : Nat → Nat → V)
    (runs : ∀ t, RunsIn placed (steps t) (arena t) (arena (t + 1))) (t : Nat) :
    ∀ b i, (∃ s, s < t ∧ (steps s).writes b i = true) → t ≤ placed[b].hi + 1 →
      arena t (placed[b].off + i) = run steps start t b i := by
  induction t with
  | zero => exact fun _ _ ⟨_, h, _⟩ _ => absurd h (Nat.not_lt_zero _)
  | succ t ih =>
    intro b i ⟨s, before, wrote⟩ alive
    have same : (steps t).value (view placed (arena t)) = (steps t).value (run steps start t) :=
      (steps t).only _ _ fun c j h =>
        have r := scheduled.reads t c j h
        ih c j r.2 (Nat.le_succ_of_le r.1)
    by_cases now : (steps t).writes b i = true
    · rw [(runs t).1 b i now, same]
      simp [run, now]
    · have earlier : s < t := by
        rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ before) with h | h
        · exact h
        · exact absurd (h ▸ wrote) now
      have kept : arena (t + 1) (placed[b].off + i) = arena t (placed[b].off + i) := by
        refine (runs t).2 _ fun c j writes meet => ?_
        have hc := scheduled.writes t c j writes
        have hb := scheduled.writes s b i wrote
        by_cases e : c = b
        · subst e
          exact now (Nat.add_left_cancel meet ▸ writes)
        · have := valid.apart e (by simp only [together, Bool.and_eq_true, decide_eq_true_eq]; omega)
          simp only [Apart] at this
          omega
      rw [kept, ih b i ⟨s, earlier, wrote⟩ (by omega)]
      simp [run, now]

-- What a step reads in the arena is what it would read in buffers of their own.
theorem reads_eq {placed : List Placed} (valid : Valid placed) {V : Type} {steps : Nat → Step placed.length V}
    (scheduled : Scheduled placed steps) (start : Contents placed.length V) (arena : Nat → Nat → V)
    (runs : ∀ t, RunsIn placed (steps t) (arena t) (arena (t + 1))) (t : Nat) :
    (steps t).value (view placed (arena t)) = (steps t).value (run steps start t) :=
  (steps t).only _ _ fun b i h =>
    have r := scheduled.reads t b i h
    arena_eq valid scheduled start arena runs t b i r.2 (Nat.le_succ_of_le r.1)

end ArenaPlacement
