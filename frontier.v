(* frontier.v: theorems built on the type I conditions, the Maxwell stress tensor, the flat-slice theorem and its torus
   form, the curvature engine and its bridge to Coquelicot's partial derivatives, all of nacelle.v.
   1. Bilinear forms, Gram matrices of frames on Laurent polynomials, and orthonormal pairs from null pairs.
   2. Atoms bound by polynomial relations in the other variables, equality modulo them, and reflected curvature.
   3. The null, weak, strong and dominant conditions for every observer on an orthonormal frame, diagonal type I
      tensors, and the Maxwell stress tensor of any field, which meets all four.
   4. The Reissner-Nordstrom metric on its static domain f(r) > 0: its inverse metric and the Einstein tensor of its
      partial derivatives, equal on the static observer's orthonormal frame to 8 pi times the stress tensor of the
      Coulomb field of charge Q, which obeys both of Maxwell's equations and meets all four conditions.
   5. Goedel's universe: its inverse metric and Einstein tensor from its partial derivatives, equal on the fluid's
      orthonormal frame to 8 pi times a stiff fluid of positive density meeting all four conditions, and its closed
      timelike circles where sinh r > 1.
   6. Inhomogeneous cylindrically symmetric Goedel-type spacetimes: the inverse metric, orthonormal frame, coordinate
      and frame Einstein tensors from the metric's partial derivatives, absence of closed causal curves where H^2 < D^2,
      exact null-condition inequalities, and a Gronwall uniqueness theorem showing that under the null condition a
      single zero of H' forces H' = 0, constant H and D'' <= 0 across the interval, excluding localized rotation.
   7. The homogeneous Goedel-type universes of Reboucas and Tiomno as an instance of section 6: exact ranges for all
      four conditions (m^2 <= 4 w^2 for null and strong, m^2 <= 3 w^2 for weak, m^2 <= 2 w^2 for dominant and all
      four), closed timelike curves for m^2 < 4 w^2, and absence of closed causal curves for m^2 >= 4 w^2, where the
      weak condition fails and the null condition holds only on the boundary m^2 = 4 w^2. *)

Require Import nacelle.
From Stdlib Require Import Reals Lra Psatz Lia List ZArith QArith Qreals FunctionalExtensionality.
From Coquelicot Require Import Coquelicot.

Local Open Scope R_scope.

(* 1. Bilinear forms on 4-vectors, Laurent-polynomial Gram matrices, and orthonormal pairs from null pairs *)
Definition bil (g : nat -> nat -> R) (u v : nat -> R) : R := sum4 (fun i => sum4 (fun j => u i * g i j * v j)).

Lemma bil_ext g g' u u' v v' :
  (forall i j, (i < 4)%nat -> (j < 4)%nat -> g i j = g' i j) ->
  (forall i, (i < 4)%nat -> u i = u' i) ->
  (forall j, (j < 4)%nat -> v j = v' j) ->
  bil g u v = bil g' u' v'.
Proof. intros Hg Hu Hv. unfold bil, sum4. rewrite !Hg, !Hu, !Hv by lia. reflexivity. Qed.

Lemma bil_lin_l g u v w p q : bil g (fun i => p * u i + q * v i) w = p * bil g u w + q * bil g v w.
Proof. unfold bil, sum4. ring. Qed.

Lemma bil_lin_r g u v w p q : bil g u (fun j => p * v j + q * w j) = p * bil g u v + q * bil g u w.
Proof. unfold bil, sum4. ring. Qed.

Lemma bil_scal_l g u v c : bil g (fun i => c * u i) v = c * bil g u v.
Proof. unfold bil, sum4. ring. Qed.

Lemma bil_scal_r g u v c : bil g u (fun j => c * v j) = c * bil g u v.
Proof. unfold bil, sum4. ring. Qed.

(* a null pair with g(k, l) = g(l, k) = -1 gives the orthonormal pair p k + q l, p k - q l whenever 2 p q = 1 *)
Theorem null_pair_orthonormal g k l p q : bil g k k = 0 -> bil g l l = 0 -> bil g k l = -1 -> bil g l k = -1 ->
  2 * p * q = 1 ->
  bil g (fun i => p * k i + q * l i) (fun j => p * k j + q * l j) = -1 /\
  bil g (fun i => p * k i + - q * l i) (fun j => p * k j + - q * l j) = 1 /\
  bil g (fun i => p * k i + q * l i) (fun j => p * k j + - q * l j) = 0.
Proof.
  intros Hkk Hll Hkl Hlk Hpq. rewrite !bil_lin_l, !bil_lin_r, Hkk, Hll, Hkl, Hlk. repeat split; nra.
Qed.

Definition gram (g : nat -> nat -> lp) (va vb : nat -> lp) : lp :=
  lsum4 (fun i => lsum4 (fun j => lp_mul (lp_mul (va i) (g i j)) (vb j))).

Definition metric_on (A O : list R) (g : nat -> nat -> lp) (va vb : nat -> lp) : R :=
  bil (fun i j => lev A O (g i j)) (fun i => lev A O (va i)) (fun j => lev A O (vb j)).

Lemma gram_ev A O g va vb : List.Forall (fun x => x <> 0) A -> lev A O (gram g va vb) = metric_on A O g va vb.
Proof.
  intros HA. unfold gram, metric_on, bil, lsum4, sum4. rewrite !lev_add. rewrite !(lev_mul A O) by exact HA.
  reflexivity.
Qed.

Lemma gram_same (same : lp -> lp -> bool) A O g va vb t : List.Forall (fun x => x <> 0) A ->
  (forall p q, same p q = true -> lev A O p = lev A O q) ->
  same (gram g va vb) t = true -> metric_on A O g va vb = lev A O t.
Proof. intros HA Hs H. rewrite <- gram_ev by exact HA. exact (Hs _ _ H). Qed.

Lemma gram_value A O wi g va vb t : List.Forall (fun x => x <> 0) A -> nth 0 O 1 ^ 2 = 1 - nth wi A 1 ->
  lp_eqb (lp_reduce wi (gram g va vb)) (lp_reduce wi t) = true -> metric_on A O g va vb = lev A O t.
Proof.
  intros HA Hc H. apply (gram_same (fun p q => lp_eqb (lp_reduce wi p) (lp_reduce wi q)) A O g va vb t HA); [| exact H].
  intros p q Hpq. unfold lp_eqb in Hpq. apply (lp_zero_eq A O) in Hpq.
  rewrite !lp_reduce_correct in Hpq by assumption. exact Hpq.
Qed.

Definition lp_of (e : rx) : lp := match rx_norm e with Some p => p | None => nil end.

Lemma lev_lp_of A O e p : List.Forall (fun v => v <> 0) A -> rx_norm e = Some p -> lev A O (lp_of e) = rx_eval A O e.
Proof. intros HA H. unfold lp_of. rewrite H. symmetry. exact (rx_norm_correct A O HA e p H). Qed.

(* the value of a Laurent polynomial written out, at values written out *)
Ltac lev_lit := cbn [lev]; unfold mev; cbn [fst snd zev nev]; unfold Q2R; simpl.

Lemma exp_gt_1 t : 0 < t -> 1 < exp t.
Proof. intros H. rewrite <- exp_0. apply exp_increasing, H. Qed.

Lemma mvt_on (f df : R -> R) (a b : R) :
  (forall s, Rmin a b <= s <= Rmax a b -> is_derive f s (df s)) ->
  exists s, Rmin a b <= s <= Rmax a b /\ f b - f a = df s * (b - a).
Proof.
  intros Hd.
  assert (D1 : forall s, Rmin a b < s < Rmax a b -> is_derive f s (df s)) by (intros s Hs; apply Hd; lra).
  assert (D2 : forall s, Rmin a b <= s <= Rmax a b -> continuity_pt f s).
  { intros s Hs. apply derivable_continuous_pt. exists (df s). unfold derivable_pt_abs. apply is_derive_Reals, Hd, Hs. }
  exact (MVT_gen f a b df D1 D2).
Qed.

(* 2. An atom k bound to a Laurent polynomial P in the other variables: monomials are first multiplied by the power
   of the atom that clears its negative exponents, then each positive power of it is replaced by that power of P *)
Lemma powerRZ_one n : powerRZ 1 n = 1.
Proof. destruct n; simpl; [reflexivity | apply pow1 | rewrite pow1; apply Rinv_1]. Qed.

Definition zget (k : nat) (z : list Z) : Z := nth k z 0%Z.

Fixpoint zset0 (k : nat) (z : list Z) : list Z :=
  match z, k with
  | nil, _ => nil
  | _ :: z', O => 0%Z :: z'
  | e :: z', S k' => e :: zset0 k' z'
  end.

Lemma zev_zset0 A k z : zev A z = zev A (zset0 k z) * powerRZ (nth k A 1) (zget k z).
Proof.
  revert A k. induction z as [| e z IH]; intros A k.
  - destruct k; cbn [zset0]; unfold zget; simpl; rewrite zev_nil; ring.
  - destruct k as [| k]; destruct A as [| x A].
    + cbn [zset0 zev nth]. unfold zget. simpl. rewrite powerRZ_one. ring.
    + cbn [zset0 zev nth]. unfold zget. simpl. ring.
    + cbn [zset0 zev nth]. unfold zget. simpl. rewrite powerRZ_one. ring.
    + cbn [zset0 zev nth]. rewrite (IH A k). unfold zget. simpl. ring.
Qed.

Definition subst_term (k : nat) (P : lp) (t : mono * Q) : lp :=
  match zget k (fst (fst t)) with
  | Zpos n => lp_tmul ((zset0 k (fst (fst t)), snd (fst t)), snd t) (lp_pow P (Pos.to_nat n))
  | _ => t :: nil
  end.

Fixpoint lp_subst (k : nat) (P : lp) (p : lp) : lp :=
  match p with nil => nil | t :: p' => lp_add (subst_term k P t) (lp_subst k P p') end.

Lemma lev_subst_term A O k P t : List.Forall (fun x => x <> 0) A -> nth k A 1 = lev A O P ->
  lev A O (subst_term k P t) = lev A O (t :: nil).
Proof.
  intros HA HP. destruct t as [[z n] q]. unfold subst_term. cbn [fst snd].
  destruct (zget k z) as [| p | p] eqn:Ez; try reflexivity.
  rewrite lev_tmul by exact HA. rewrite lev_pow by exact HA. cbn [lev fst snd]. unfold mev. cbn [fst snd].
  rewrite (zev_zset0 A k z), Ez. rewrite <- HP. simpl powerRZ. ring.
Qed.

Lemma lev_subst A O k P p : List.Forall (fun x => x <> 0) A -> nth k A 1 = lev A O P ->
  lev A O (lp_subst k P p) = lev A O p.
Proof.
  intros HA HP. induction p as [| t p IH]; [reflexivity |].
  cbn [lp_subst]. rewrite lev_add, lev_subst_term, IH by assumption. destruct t as [m q]. cbn [lev]. ring.
Qed.

Fixpoint zat (k : nat) (m : Z) : list Z := match k with O => m :: nil | S k' => 0%Z :: zat k' m end.

Lemma zev_zat A k m : zev A (zat k m) = powerRZ (nth k A 1) m.
Proof.
  revert A. induction k as [| k IH]; intros [| x A].
  - cbn [zat zev nth]. rewrite powerRZ_one. reflexivity.
  - cbn [zat zev nth]. rewrite zev_nil. ring.
  - cbn [zat zev nth]. rewrite powerRZ_one. reflexivity.
  - cbn [zat zev nth]. rewrite IH. simpl. ring.
Qed.

Fixpoint min_exp (k : nat) (p : lp) : Z :=
  match p with nil => 0%Z | t :: p' => Z.min (zget k (fst (fst t))) (min_exp k p') end.

Definition clear_atom (k : nat) (p : lp) : lp := lp_tmul ((zat k (- min_exp k p), nil), 1 # 1) p.

Lemma lev_clear A O k p : List.Forall (fun x => x <> 0) A ->
  lev A O (clear_atom k p) = powerRZ (nth k A 1) (- min_exp k p) * lev A O p.
Proof.
  intros HA. unfold clear_atom. rewrite lev_tmul by exact HA. cbn [fst snd]. unfold mev. cbn [fst snd].
  rewrite zev_zat, nev_nil. unfold Q2R. simpl. field.
Qed.

Lemma nth_nonzero A k : List.Forall (fun x => x <> 0) A -> nth k A 1 <> 0.
Proof.
  intros HA. revert k. induction HA as [| x A Hx HA IH]; intros [| k]; simpl; [lra | lra | exact Hx | apply IH].
Qed.

(* the relations, each an atom and the polynomial it equals, applied in turn *)
Definition rel_step (q : lp) (kP : nat * lp) : lp := lp_subst (fst kP) (snd kP) (clear_atom (fst kP) q).

Definition rel_normal (rels : list (nat * lp)) (p : lp) : lp := fold_left rel_step rels p.

Definition rels_hold (A O : list R) (rels : list (nat * lp)) : Prop :=
  forall kP, In kP rels -> nth (fst kP) A 1 = lev A O (snd kP).

Lemma rel_normal_zero A O rels p : List.Forall (fun x => x <> 0) A -> rels_hold A O rels ->
  lev A O (rel_normal rels p) = 0 -> lev A O p = 0.
Proof.
  intros HA. revert p. induction rels as [| kP rels IH]; intros p Hrel H; [exact H |].
  unfold rel_normal in H. cbn [fold_left] in H. fold (rel_normal rels (rel_step p kP)) in H.
  assert (Hrel' : rels_hold A O rels) by (intros k Hk; apply Hrel; right; exact Hk).
  pose proof (IH _ Hrel' H) as H1. unfold rel_step in H1.
  rewrite lev_subst in H1 by (try exact HA; apply Hrel; left; reflexivity).
  rewrite lev_clear in H1 by exact HA.
  apply Rmult_integral in H1 as [H1 | H1]; [| exact H1].
  exfalso. revert H1. apply powerRZ_NOR, nth_nonzero, HA.
Qed.

Lemma lp_zero_val A O p : lp_zero p = true -> lev A O p = 0.
Proof. intros H. destruct p; [reflexivity | discriminate]. Qed.

(* comparison modulo the relations alone, or modulo the relations and c^2 = 1 - w with w at wi *)
Definition same_rel0 (rels : list (nat * lp)) (p t : lp) : bool := lp_zero (rel_normal rels (lp_add p (lp_neg t))).

Lemma same_rel0_correct A O rels : List.Forall (fun x => x <> 0) A -> rels_hold A O rels ->
  forall p t, same_rel0 rels p t = true -> lev A O p = lev A O t.
Proof.
  intros HA Hrel p t H. pose proof (rel_normal_zero A O rels _ HA Hrel (lp_zero_val A O _ H)) as H0.
  rewrite lev_add, lev_neg in H0. lra.
Qed.

Definition same_rel (rels : list (nat * lp)) (wi : nat) (p t : lp) : bool :=
  lp_zero (lp_reduce wi (rel_normal rels (lp_add p (lp_neg t)))).

Lemma same_rel_correct A O rels wi : List.Forall (fun x => x <> 0) A -> nth 0 O 1 ^ 2 = 1 - nth wi A 1 ->
  rels_hold A O rels -> forall p t, same_rel rels wi p t = true -> lev A O p = lev A O t.
Proof.
  intros HA Hc Hrel p t H. pose proof (lp_zero_val A O _ H) as H0.
  rewrite lp_reduce_correct in H0 by assumption.
  pose proof (rel_normal_zero A O rels _ HA Hrel H0) as H1.
  rewrite lev_add, lev_neg in H1. lra.
Qed.

(* the curvature check in two halves, for metrics whose inverse holds modulo relations *)
Definition inv_check (same : lp -> lp -> bool) (g gi : nat -> nat -> lp) : bool :=
  forallb (fun a => forallb (fun b => same (lsum4 (fun k => lp_mul (g a k) (gi k b)))
                                         (if Nat.eqb a b then lp_one else nil)) (seq 0 4)) (seq 0 4).

Lemma inv_check_correct (same : lp -> lp -> bool) A O g gi : List.Forall (fun x => x <> 0) A ->
  (forall p t, same p t = true -> lev A O p = lev A O t) -> inv_check same g gi = true ->
  forall a b, (a < 4)%nat -> (b < 4)%nat ->
  sum4 (fun k => lev A O (g a k) * lev A O (gi k b)) = if Nat.eqb a b then 1 else 0.
Proof.
  intros HA Hs H a b Ha Hb.
  pose proof (proj1 (forallb_forall _ _) H a ltac:(apply in_seq; lia)) as Hrow.
  pose proof (proj1 (forallb_forall _ _) Hrow b ltac:(apply in_seq; lia)) as Hab.
  apply Hs in Hab. unfold lsum4 in Hab. rewrite !lev_add in Hab. rewrite !(lev_mul A O) in Hab by exact HA.
  unfold sum4. rewrite Hab. destruct (Nat.eqb a b); [apply lev_one | reflexivity].
Qed.

Definition curv_frames {T : Type} (same : lp -> T -> bool) (g gi : nat -> nat -> lp) (rules : nat -> list lp * list lp)
    (frames : list ((nat -> lp) * (nat -> lp) * T)) : bool :=
  let dgT := tab3 (fun a b k => lp_deriv (fst (rules k)) (snd (rules k)) (g a b)) in
  let ddgT := tab4 (fun a b k l => lp_deriv (fst (rules l)) (snd (rules l)) (get3 dgT a b k)) in
  let dg := get3 dgT in
  let ddg := get4 ddgT in
  let dgiT := tab3 (ldgi gi dg) in
  let GamT := tab3 (lGam gi dg) in
  let dGamT := tab4 (ldGam gi dg ddg (get3 dgiT)) in
  let RicT := tab2 (lRic (get3 GamT) (get4 dGamT)) in
  let RsV := lRs gi (get2 RicT) in
  let EinT := tab2 (lEin g (get2 RicT) RsV) in
  forallb (fun f => match f with (va, vb, t) => same (lalong (get2 EinT) va vb) t end) frames.

Theorem curv_frames_correct {T : Type} (same : lp -> T -> bool) (val : T -> R) A O g gi rules frames :
  List.Forall (fun x => x <> 0) A -> (forall p t, same p t = true -> lev A O p = val t) ->
  curv_frames same g gi rules frames = true ->
  forall va vb t, In (va, vb, t) frames ->
  along (fun a b => lev A O (g a b)) (fun a b => lev A O (gi a b)) (fun a b k => lev A O (jet1 g rules a b k))
    (fun a b k l => lev A O (jet2 g rules a b k l)) (fun a => lev A O (va a)) (fun b => lev A O (vb b)) = val t.
Proof.
  intros HA Hsame Hfr va vb t Hin. unfold curv_frames in Hfr. cbv zeta in Hfr.
  pose proof (proj1 (forallb_forall _ _) Hfr _ Hin) as Ht. cbv beta iota in Ht.
  rewrite <- (Hsame _ _ Ht).
  set (dgT := tab3 (fun a b k => lp_deriv (fst (rules k)) (snd (rules k)) (g a b))).
  set (ddgT := tab4 (fun a b k l => lp_deriv (fst (rules l)) (snd (rules l)) (get3 dgT a b k))).
  set (dgiT := tab3 (ldgi gi (get3 dgT))). set (GamT := tab3 (lGam gi (get3 dgT))).
  set (dGamT := tab4 (ldGam gi (get3 dgT) (get4 ddgT) (get3 dgiT))).
  set (RicT := tab2 (lRic (get3 GamT) (get4 dGamT))). set (RsV := lRs gi (get2 RicT)).
  set (EinT := tab2 (lEin g (get2 RicT) RsV)).
  assert (Hdgi : forall a b k, (a < 4)%nat -> (b < 4)%nat -> (k < 4)%nat ->
                   lev A O (get3 dgiT a b k) = dgi (fun p q => lev A O (gi p q)) (fun p q r => lev A O (get3 dgT p q r)) a b k)
    by (intros; unfold dgiT; rewrite get3_tab3 by assumption; apply (ldgi_ev A O HA)).
  assert (HGam : forall l m k, (l < 4)%nat -> (m < 4)%nat -> (k < 4)%nat ->
                   lev A O (get3 GamT l m k) = Gam (fun p q => lev A O (gi p q)) (fun p q r => lev A O (get3 dgT p q r)) l m k)
    by (intros; unfold GamT; rewrite get3_tab3 by assumption; apply (lGam_ev A O HA)).
  assert (HdGam : forall l m k n, (l < 4)%nat -> (m < 4)%nat -> (k < 4)%nat -> (n < 4)%nat ->
                    lev A O (get4 dGamT l m k n) =
                    dGam (fun p q => lev A O (gi p q)) (fun p q r => lev A O (get3 dgT p q r))
                      (fun p q r s => lev A O (get4 ddgT p q r s)) l m k n)
    by (intros; unfold dGamT; rewrite get4_tab4 by assumption; apply (ldGam_ev A O HA); assumption).
  assert (HRic : forall m k, (m < 4)%nat -> (k < 4)%nat ->
                   lev A O (get2 RicT m k) =
                   Ric (fun p q => lev A O (gi p q)) (fun p q r => lev A O (get3 dgT p q r))
                     (fun p q r s => lev A O (get4 ddgT p q r s)) m k)
    by (intros; unfold RicT; rewrite get2_tab2 by assumption; apply (lRic_ev A O HA); assumption).
  assert (HEin : forall m k, (m < 4)%nat -> (k < 4)%nat ->
                   lev A O (get2 EinT m k) =
                   Ein (fun p q => lev A O (g p q)) (fun p q => lev A O (gi p q))
                     (fun p q r => lev A O (get3 dgT p q r)) (fun p q r s => lev A O (get4 ddgT p q r s)) m k)
    by (intros; unfold EinT; rewrite get2_tab2 by assumption;
        apply (lEin_ev A O HA); [exact HRic | apply (lRs_ev A O HA), HRic | assumption | assumption]).
  rewrite (lalong_ev A O HA g gi (get3 dgT) (get4 ddgT) (get2 EinT) va vb HEin).
  apply along_ext; intros; try reflexivity.
  - unfold dgT. rewrite get3_tab3 by assumption. reflexivity.
  - unfold ddgT. rewrite get4_tab4 by assumption. unfold dgT. rewrite get3_tab3 by assumption. reflexivity.
Qed.

(* the coordinate basis and 4x4 frame target grids *)
Definition cb (a : nat) : nat -> lp := fun i => if Nat.eqb i a then lp_one else nil.

Definition frame_grid {T : Type} (va vb : nat -> nat -> lp) (t : nat -> nat -> T) :
    list ((nat -> lp) * (nat -> lp) * T) :=
  flat_map (fun a => map (fun b => (va a, vb b, t a b)) (seq 0 4)) (seq 0 4).

Lemma in_frame_grid {T : Type} (va vb : nat -> nat -> lp) (t : nat -> nat -> T) a b :
  (a < 4)%nat -> (b < 4)%nat -> In (va a, vb b, t a b) (frame_grid va vb t).
Proof.
  intros Ha Hb. unfold frame_grid. apply in_flat_map. exists a. split; [apply in_seq; lia |].
  apply in_map_iff. exists b. split; [reflexivity | apply in_seq; lia].
Qed.

Lemma along_bil g gi dg ddg va vb : along g gi dg ddg va vb = bil (Ein g gi dg ddg) va vb.
Proof. unfold along, bil, sum4. ring. Qed.

Lemma lev_cb A O a i : lev A O (cb a i) = if Nat.eqb i a then 1 else 0.
Proof. unfold cb. destruct (Nat.eqb i a); [apply lev_one | reflexivity]. Qed.

Lemma Ein_along_cb A O g gi dg ddg i j : (i < 4)%nat -> (j < 4)%nat ->
  Ein g gi dg ddg i j = along g gi dg ddg (fun a => lev A O (cb i a)) (fun b => lev A O (cb j b)).
Proof.
  intros Hi Hj. unfold along, sum4. rewrite !lev_cb.
  destruct i as [| [| [| [| i]]]]; [| | | | lia];
    destruct j as [| [| [| [| j]]]]; try lia; cbn [Nat.eqb]; ring.
Qed.

(* 3. The energy conditions of a tensor T_ab on an orthonormal frame, index 0 timelike, for every vector k: T(k, k)
   and the flux -T^a_b k^b, whose components are T_0b k^b and -T_ib k^b *)
Definition TQ (T : nat -> nat -> R) (k : nat -> R) : R := sum4 (fun a => sum4 (fun b => T a b * k a * k b)).
Definition eta4 (k : nat -> R) : R :=
  - (k 0%nat * k 0%nat) + k 1%nat * k 1%nat + k 2%nat * k 2%nat + k 3%nat * k 3%nat.
Definition mink (p k : nat -> R) : R :=
  - (p 0%nat * k 0%nat) + p 1%nat * k 1%nat + p 2%nat * k 2%nat + p 3%nat * k 3%nat.
Definition trT (T : nat -> nat -> R) : R := - T 0%nat 0%nat + T 1%nat 1%nat + T 2%nat 2%nat + T 3%nat 3%nat.
Definition flux (T : nat -> nat -> R) (k : nat -> R) (a : nat) : R :=
  if Nat.eqb a 0 then sum4 (fun b => T 0%nat b * k b) else - sum4 (fun b => T a b * k b).

Definition nec4 T := forall k, eta4 k = 0 -> 0 <= TQ T k.
Definition wec4 T := forall k, eta4 k <= 0 -> 0 <= TQ T k.
Definition sec4 T := forall k, eta4 k <= 0 -> 0 <= TQ T k - trT T / 2 * eta4 k.
Definition dec4 T := forall k, 0 <= k 0%nat -> eta4 k <= 0 -> 0 <= flux T k 0%nat /\ eta4 (flux T k) <= 0.
Definition all_conditions T := nec4 T /\ wec4 T /\ sec4 T /\ dec4 T.

Lemma TQ_flux T k : TQ T k = - mink (flux T k) k.
Proof. unfold TQ, mink, flux, sum4. cbn [Nat.eqb]. ring. Qed.

Lemma cs3 a1 a2 a3 b1 b2 b3 :
  (a1 * b1 + a2 * b2 + a3 * b3) * (a1 * b1 + a2 * b2 + a3 * b3)
  <= (a1 * a1 + a2 * a2 + a3 * a3) * (b1 * b1 + b2 * b2 + b3 * b3).
Proof.
  assert (H : (a1 * a1 + a2 * a2 + a3 * a3) * (b1 * b1 + b2 * b2 + b3 * b3)
              - (a1 * b1 + a2 * b2 + a3 * b3) * (a1 * b1 + a2 * b2 + a3 * b3)
              = (a1 * b2 - a2 * b1) ^ 2 + (a1 * b3 - a3 * b1) ^ 2 + (a2 * b3 - a3 * b2) ^ 2) by ring.
  pose proof (pow2_ge_0 (a1 * b2 - a2 * b1)). pose proof (pow2_ge_0 (a1 * b3 - a3 * b1)).
  pose proof (pow2_ge_0 (a2 * b3 - a3 * b2)). lra.
Qed.

Lemma sq_le_nonneg s t : 0 <= t -> s * s <= t * t -> s <= t.
Proof. intros Ht H. nra. Qed.

(* two future causal vectors have a non-positive product *)
Lemma reverse_cs p k : 0 <= p 0%nat -> 0 <= k 0%nat -> eta4 p <= 0 -> eta4 k <= 0 -> mink p k <= 0.
Proof.
  intros Hp Hk Hep Hek. unfold eta4 in *. unfold mink.
  pose proof (cs3 (p 1%nat) (p 2%nat) (p 3%nat) (k 1%nat) (k 2%nat) (k 3%nat)) as Hcs.
  assert (Hm : (p 1%nat * p 1%nat + p 2%nat * p 2%nat + p 3%nat * p 3%nat)
               * (k 1%nat * k 1%nat + k 2%nat * k 2%nat + k 3%nat * k 3%nat)
               <= (p 0%nat * k 0%nat) * (p 0%nat * k 0%nat)).
  { replace ((p 0%nat * k 0%nat) * (p 0%nat * k 0%nat)) with ((p 0%nat * p 0%nat) * (k 0%nat * k 0%nat)) by ring.
    apply Rmult_le_compat; nra. }
  pose proof (sq_le_nonneg _ _ (Rmult_le_pos _ _ Hp Hk) (Rle_trans _ _ _ Hcs Hm)). lra.
Qed.

(* a causal future flux for every future causal observer gives the weak and null conditions *)
Lemma dec_wec T : dec4 T -> wec4 T.
Proof.
  intros H k Hk. destruct (Rle_or_lt 0 (k 0%nat)) as [H0 | H0].
  - destruct (H k H0 Hk) as [Hf0 Hf]. rewrite TQ_flux.
    pose proof (reverse_cs (flux T k) k Hf0 H0 Hf Hk). lra.
  - set (k' := fun i => - k i).
    assert (E : TQ T k = TQ T k') by (unfold TQ, k', sum4; ring).
    assert (Hk' : eta4 k' <= 0) by (unfold eta4, k' in *; lra).
    assert (H0' : 0 <= k' 0%nat) by (unfold k'; lra).
    destruct (H k' H0' Hk') as [Hf0 Hf]. rewrite E, TQ_flux.
    pose proof (reverse_cs (flux T k') k' Hf0 H0' Hf Hk'). lra.
Qed.

Lemma wec_nec T : wec4 T -> nec4 T.
Proof. intros H k Hk. apply H. lra. Qed.

Lemma traceless_sec T : trT T = 0 -> wec4 T -> sec4 T.
Proof. intros Htr H k Hk. rewrite Htr. pose proof (H k Hk). lra. Qed.

(* the conditions are cones: a positive multiple of a tensor meeting them meets them *)
Lemma all_conditions_scale c T : 0 < c -> all_conditions T -> all_conditions (fun a b => c * T a b).
Proof.
  intros Hc (Hn & Hw & Hs & Hd). unfold all_conditions, nec4, wec4, sec4, dec4 in *.
  assert (EQ : forall k, TQ (fun a b => c * T a b) k = c * TQ T k) by (intros k; unfold TQ, sum4; ring).
  assert (ET : trT (fun a b => c * T a b) = c * trT T) by (unfold trT; ring).
  assert (EF : forall k a, flux (fun a b => c * T a b) k a = c * flux T k a)
    by (intros k a; unfold flux, sum4; destruct (Nat.eqb a 0); ring).
  split; [| split; [| split]].
  - intros k Hk. rewrite EQ. pose proof (Hn k Hk). nra.
  - intros k Hk. rewrite EQ. pose proof (Hw k Hk). nra.
  - intros k Hk. rewrite EQ, ET. pose proof (Hs k Hk).
    replace (c * TQ T k - c * trT T / 2 * eta4 k) with (c * (TQ T k - trT T / 2 * eta4 k)) by field. nra.
  - intros k H0 Hk. destruct (Hd k H0 Hk) as [H1 H2]. split; [rewrite EF; nra |].
    assert (E : eta4 (flux (fun a b => c * T a b) k) = c * c * eta4 (flux T k)) by (unfold eta4; rewrite !EF; ring).
    rewrite E. nra.
Qed.

(* the Maxwell stress tensor of the fields E, B on the frame, in the normalization of section 2 of nacelle.v *)
Definition mE (e1 e2 e3 : R) (i : nat) : R := match i with 1%nat => e1 | 2%nat => e2 | 3%nat => e3 | _ => 0 end.
Definition mP (e1 e2 e3 b1 b2 b3 : R) (i : nat) : R :=
  match i with 1%nat => P1 e2 e3 b2 b3 | 2%nat => P2 e1 e3 b1 b3 | 3%nat => P3 e1 e2 b1 b2 | _ => 0 end.
Definition maxwellT (e1 e2 e3 b1 b2 b3 : R) (a b : nat) : R :=
  match a, b with
  | 0%nat, 0%nat => u e1 e2 e3 b1 b2 b3
  | 0%nat, _ => - mP e1 e2 e3 b1 b2 b3 b
  | _, 0%nat => - mP e1 e2 e3 b1 b2 b3 a
  | _, _ => (if Nat.eqb a b then u e1 e2 e3 b1 b2 b3 else 0)
            - mE e1 e2 e3 a * mE e1 e2 e3 b - mE b1 b2 b3 a * mE b1 b2 b3 b
  end.

(* the flux of every observer has the norm of the observer times the invariant u^2 - |E x B|^2 *)
Lemma maxwell_flux_norm e1 e2 e3 b1 b2 b3 k :
  eta4 (flux (maxwellT e1 e2 e3 b1 b2 b3) k)
  = (u e1 e2 e3 b1 b2 b3 * u e1 e2 e3 b1 b2 b3
     - (P1 e2 e3 b2 b3 * P1 e2 e3 b2 b3 + P2 e1 e3 b1 b3 * P2 e1 e3 b1 b3 + P3 e1 e2 b1 b2 * P3 e1 e2 b1 b2))
    * eta4 k.
Proof. unfold eta4, flux, maxwellT, sum4, mE, mP, u, P1, P2, P3, E2, B2. cbn [Nat.eqb]. field. Qed.

Lemma maxwell_trace e1 e2 e3 b1 b2 b3 : trT (maxwellT e1 e2 e3 b1 b2 b3) = 0.
Proof. unfold trT, maxwellT, mE, u, E2, B2. cbn [Nat.eqb]. field. Qed.

Theorem maxwell_all_conditions e1 e2 e3 b1 b2 b3 : all_conditions (maxwellT e1 e2 e3 b1 b2 b3).
Proof.
  assert (Hd : dec4 (maxwellT e1 e2 e3 b1 b2 b3)).
  { intros k H0 Hk. pose proof (maxwell_DEC_flux e1 e2 e3 b1 b2 b3) as HP.
    pose proof (maxwell_energy_nonneg e1 e2 e3 b1 b2 b3) as Hu.
    set (p := fun i : nat => match i with 0%nat => u e1 e2 e3 b1 b2 b3 | _ => mP e1 e2 e3 b1 b2 b3 i end).
    assert (Hp : eta4 p <= 0) by (unfold eta4, p, mP; lra).
    pose proof (reverse_cs p k Hu H0 Hp Hk) as Hpk. split.
    - replace (flux (maxwellT e1 e2 e3 b1 b2 b3) k 0%nat) with (- mink p k)
        by (unfold flux, mink, maxwellT, sum4, p; cbn [Nat.eqb]; ring). lra.
    - rewrite maxwell_flux_norm. nra. }
  pose proof (dec_wec _ Hd) as Hw.
  split; [apply wec_nec, Hw | split; [exact Hw | split; [apply traceless_sec; [apply maxwell_trace | exact Hw] | exact Hd]]].
Qed.

(* the identity matrix on the frame, a stiff fluid whose density and pressures are all 1, meets all four, the
   dominant one at its edge: every observer's flux has the observer's own norm *)
Lemma all_conditions_identity : all_conditions (fun a b => if Nat.eqb a b then 1 else 0).
Proof.
  unfold all_conditions, nec4, wec4, sec4, dec4, TQ, trT, flux, eta4, sum4. cbn [Nat.eqb].
  split; [| split; [| split]]; intros; [nra | nra | nra | split; nra].
Qed.

(* the conditions read a tensor at indices 0 to 3 alone *)
Lemma TQ_ext T T' : (forall a b, (a < 4)%nat -> (b < 4)%nat -> T a b = T' a b) -> forall k, TQ T k = TQ T' k.
Proof. intros H k. unfold TQ, sum4. rewrite !H by lia. reflexivity. Qed.

Lemma nec4_ext T T' : (forall a b, (a < 4)%nat -> (b < 4)%nat -> T a b = T' a b) -> (nec4 T <-> nec4 T').
Proof.
  intros H. unfold nec4. split; intros Hn k Hk; [rewrite <- (TQ_ext T T' H) | rewrite (TQ_ext T T' H)]; apply Hn, Hk.
Qed.

Lemma wec4_ext T T' : (forall a b, (a < 4)%nat -> (b < 4)%nat -> T a b = T' a b) -> (wec4 T <-> wec4 T').
Proof.
  intros H. unfold wec4. split; intros Hw k Hk; [rewrite <- (TQ_ext T T' H) | rewrite (TQ_ext T T' H)]; apply Hw, Hk.
Qed.

Lemma sec4_ext T T' : (forall a b, (a < 4)%nat -> (b < 4)%nat -> T a b = T' a b) -> (sec4 T <-> sec4 T').
Proof.
  intros H. assert (ET : trT T = trT T') by (unfold trT; rewrite !H by lia; reflexivity).
  unfold sec4. split; intros Hs k Hk;
    [rewrite <- (TQ_ext T T' H), <- ET | rewrite (TQ_ext T T' H), ET]; apply Hs, Hk.
Qed.

Lemma dec4_ext T T' : (forall a b, (a < 4)%nat -> (b < 4)%nat -> T a b = T' a b) -> (dec4 T <-> dec4 T').
Proof.
  intros H. assert (EF : forall k a, (a < 4)%nat -> flux T k a = flux T' k a)
    by (intros k a Ha; unfold flux, sum4; rewrite !H by lia; reflexivity).
  assert (EE : forall k, eta4 (flux T k) = eta4 (flux T' k))
    by (intros k; unfold eta4; rewrite !EF by lia; reflexivity).
  unfold dec4. split; intros Hd k H0 Hk;
    [rewrite <- (EF k 0%nat), <- EE by lia | rewrite (EF k 0%nat), EE by lia]; apply Hd; assumption.
Qed.

Lemma all_conditions_ext T T' : (forall a b, (a < 4)%nat -> (b < 4)%nat -> T a b = T' a b) ->
  all_conditions T -> all_conditions T'.
Proof.
  intros H (Hn & Hw & Hs & Hd). split; [| split; [| split]].
  - exact (proj1 (nec4_ext T T' H) Hn).
  - exact (proj1 (wec4_ext T T' H) Hw).
  - exact (proj1 (sec4_ext T T' H) Hs).
  - exact (proj1 (dec4_ext T T' H) Hd).
Qed.

(* a diagonal tensor on the frame is of type I, and all four conditions reduce to inequalities on its entries *)
Definition diag4 (d0 d1 d2 d3 : R) (a b : nat) : R :=
  if Nat.eqb a b then match a with 0%nat => d0 | 1%nat => d1 | 2%nat => d2 | _ => d3 end else 0.

Lemma TQ_diag d0 d1 d2 d3 k : TQ (diag4 d0 d1 d2 d3) k = Tdiag d0 d1 d2 d3 (k 0%nat) (k 1%nat) (k 2%nat) (k 3%nat).
Proof. unfold TQ, sum4, diag4, Tdiag. cbn [Nat.eqb]. ring. Qed.

Definition v4 (k0 k1 k2 k3 : R) (i : nat) : R :=
  match i with 0%nat => k0 | 1%nat => k1 | 2%nat => k2 | _ => k3 end.

Lemma nec4_diag d0 d1 d2 d3 : nec4 (diag4 d0 d1 d2 d3) <-> 0 <= d0 + d1 /\ 0 <= d0 + d2 /\ 0 <= d0 + d3.
Proof.
  split.
  - intros H. apply (proj1 (typeI_NEC d0 d1 d2 d3)). intros k0 k1 k2 k3 Hk.
    pose proof (H (v4 k0 k1 k2 k3) ltac:(unfold eta4, v4; lra)) as Hk'.
    rewrite TQ_diag in Hk'. exact Hk'.
  - intros H k Hk. rewrite TQ_diag. apply (proj2 (typeI_NEC d0 d1 d2 d3) H). unfold eta4 in Hk. lra.
Qed.

Lemma wec4_diag d0 d1 d2 d3 : wec4 (diag4 d0 d1 d2 d3) <-> 0 <= d0 /\ 0 <= d0 + d1 /\ 0 <= d0 + d2 /\ 0 <= d0 + d3.
Proof.
  split.
  - intros H. apply (proj1 (typeI_WEC d0 d1 d2 d3)). intros k0 k1 k2 k3 Hk.
    pose proof (H (v4 k0 k1 k2 k3) ltac:(unfold eta4, v4; lra)) as Hk'.
    rewrite TQ_diag in Hk'. exact Hk'.
  - intros H k Hk. rewrite TQ_diag. apply (proj2 (typeI_WEC d0 d1 d2 d3) H). unfold eta4 in Hk. lra.
Qed.

Lemma sec4_diag d0 d1 d2 d3 :
  sec4 (diag4 d0 d1 d2 d3) <-> 0 <= d0 + d1 + d2 + d3 /\ 0 <= d0 + d1 /\ 0 <= d0 + d2 /\ 0 <= d0 + d3.
Proof.
  set (s0 := (d0 + d1 + d2 + d3) / 2). set (s1 := (d0 + d1 - d2 - d3) / 2).
  set (s2 := (d0 + d2 - d1 - d3) / 2). set (s3 := (d0 + d3 - d1 - d2) / 2).
  assert (E : forall k, TQ (diag4 d0 d1 d2 d3) k - trT (diag4 d0 d1 d2 d3) / 2 * eta4 k = TQ (diag4 s0 s1 s2 s3) k)
    by (intros k; unfold TQ, trT, eta4, diag4, sum4, s0, s1, s2, s3; cbn [Nat.eqb]; field).
  transitivity (wec4 (diag4 s0 s1 s2 s3)).
  - unfold sec4, wec4. split; intros H k Hk; [rewrite <- E | rewrite E]; exact (H k Hk).
  - eapply iff_trans; [apply wec4_diag | unfold s0, s1, s2, s3; split; intros; lra].
Qed.

Lemma dec4_diag d0 d1 d2 d3 :
  dec4 (diag4 d0 d1 d2 d3) <-> 0 <= d0 /\ Rabs d1 <= d0 /\ Rabs d2 <= d0 /\ Rabs d3 <= d0.
Proof.
  split.
  - intros H.
    destruct (H (v4 1 0 0 0) ltac:(unfold v4; lra) ltac:(unfold eta4, v4; lra)) as [H0 _].
    destruct (H (v4 1 1 0 0) ltac:(unfold v4; lra) ltac:(unfold eta4, v4; lra)) as [_ F1].
    destruct (H (v4 1 0 1 0) ltac:(unfold v4; lra) ltac:(unfold eta4, v4; lra)) as [_ F2].
    destruct (H (v4 1 0 0 1) ltac:(unfold v4; lra) ltac:(unfold eta4, v4; lra)) as [_ F3].
    unfold eta4, flux, diag4, sum4, v4 in H0, F1, F2, F3; cbn [Nat.eqb] in H0, F1, F2, F3.
    assert (Habs : forall c, c * c <= d0 * d0 -> Rabs c <= d0)
      by (intros c Hc; unfold Rabs; destruct (Rcase_abs c); nra).
    repeat split; [lra | apply Habs; lra | apply Habs; lra | apply Habs; lra].
  - intros (H0 & H1 & H2 & H3) k Hk0 Hk.
    assert (Hsq : forall c, Rabs c <= d0 -> c * c <= d0 * d0)
      by (intros c Hc; pose proof (Rabs_pos c); unfold Rabs in *; destruct (Rcase_abs c); nra).
    pose proof (proj2 (typeI_DEC_flux d0 d1 d2 d3) (conj (Hsq _ H1) (conj (Hsq _ H2) (Hsq _ H3)))
                  (k 0%nat) (k 1%nat) (k 2%nat) (k 3%nat) ltac:(unfold eta4 in Hk; lra)) as Hfl.
    unfold eta4, flux, diag4, sum4; cbn [Nat.eqb]. split; nra.
Qed.

Lemma all_conditions_diag d0 d1 d2 d3 :
  all_conditions (diag4 d0 d1 d2 d3) <->
  0 <= d0 /\ 0 <= d0 + d1 + d2 + d3 /\ Rabs d1 <= d0 /\ Rabs d2 <= d0 /\ Rabs d3 <= d0.
Proof.
  unfold all_conditions. rewrite nec4_diag, wec4_diag, sec4_diag, dec4_diag.
  pose proof (Rabs_pos d1); pose proof (Rabs_pos d2); pose proof (Rabs_pos d3).
  unfold Rabs in *; destruct (Rcase_abs d1), (Rcase_abs d2), (Rcase_abs d3); split; intros; lra.
Qed.

(* the stress tensor F_ac F_b^c - eta_ab F_cd F^cd / 4 of a field F_ab on the frame, which is 4 pi T in Gaussian
   units, and the field with E_i = F_i0 and B = (F_23, F_31, F_12) *)
Definition etad (a : nat) : R := if Nat.eqb a 0 then -1 else 1.
Definition FF (F : nat -> nat -> R) : R := sum4 (fun c => sum4 (fun d => etad c * etad d * (F c d * F c d))).
Definition maxwell_of (F : nat -> nat -> R) (a b : nat) : R :=
  sum4 (fun c => etad c * F a c * F b c) - (if Nat.eqb a b then etad a else 0) * FF F / 4.

Definition Fof (e1 e2 e3 b1 b2 b3 : R) (a b : nat) : R :=
  match a, b with
  | 1%nat, 0%nat => e1 | 0%nat, 1%nat => - e1
  | 2%nat, 0%nat => e2 | 0%nat, 2%nat => - e2
  | 3%nat, 0%nat => e3 | 0%nat, 3%nat => - e3
  | 2%nat, 3%nat => b1 | 3%nat, 2%nat => - b1
  | 3%nat, 1%nat => b2 | 1%nat, 3%nat => - b2
  | 1%nat, 2%nat => b3 | 2%nat, 1%nat => - b3
  | _, _ => 0
  end.

Lemma maxwell_of_fields e1 e2 e3 b1 b2 b3 a b : (a < 4)%nat -> (b < 4)%nat ->
  maxwell_of (Fof e1 e2 e3 b1 b2 b3) a b = maxwellT e1 e2 e3 b1 b2 b3 a b.
Proof.
  intros Ha Hb. destruct a as [| [| [| [| a]]]]; [| | | | lia]; destruct b as [| [| [| [| b]]]]; try lia;
    unfold maxwell_of, FF, sum4, etad, Fof, maxwellT, mE, mP, u, E2, B2, P1, P2, P3; cbn [Nat.eqb]; field.
Qed.

Lemma maxwell_of_ext F F' a b : (forall c d, (c < 4)%nat -> (d < 4)%nat -> F c d = F' c d) ->
  (a < 4)%nat -> (b < 4)%nat -> maxwell_of F a b = maxwell_of F' a b.
Proof. intros H Ha Hb. unfold maxwell_of, FF, sum4. rewrite !H by lia. reflexivity. Qed.

(* 4. The Reissner-Nordstrom metric in (t, r, c, ph), c = cos th, w = 1 - c^2, over the atoms r, f, w and the other
   variables c, M, Q, with f bound to 1 - 2 M / r + Q^2 / r^2, on the maximal static domain f(r) > 0 *)
Module ReissnerNordstrom.

Definition gx (a b : nat) : rx :=
  match a, b with
  | 0%nat, 0%nat => RNeg (RA 1)
  | 1%nat, 1%nat => RInv (RA 1)
  | 2%nat, 2%nat => RDiv (RPow (RA 0) 2) (RA 2)
  | 3%nat, 3%nat => RMul (RPow (RA 0) 2) (RA 2)
  | _, _ => RZ 0
  end.

Definition gix (a b : nat) : rx :=
  match a, b with
  | 0%nat, 0%nat => RNeg (RInv (RA 1))
  | 1%nat, 1%nat => RA 1
  | 2%nat, 2%nat => RDiv (RA 2) (RPow (RA 0) 2)
  | 3%nat, 3%nat => RInv (RMul (RPow (RA 0) 2) (RA 2))
  | _, _ => RZ 0
  end.

Definition g_t (a b : nat) : lp := lp_of (gx a b).
Definition gi_t (a b : nat) : lp := lp_of (gix a b).

(* d f / d r = 2 M / r^2 - 2 Q^2 / r^3 and d w / d c = - 2 c *)
Definition f_r : lp :=
  lp_of (RSub (RDiv (RMul (RZ 2) (RO 1)) (RPow (RA 0) 2))
              (RDiv (RMul (RZ 2) (RPow (RO 2) 2)) (RPow (RA 0) 3))).
Definition w_c : lp := lp_of (RMul (RZ (-2)) (RO 0)).

Definition rules_t (k : nat) : list lp * list lp :=
  match k with
  | 1%nat => ((lp_one :: f_r :: nil :: nil), (nil :: nil :: nil :: nil))
  | 2%nat => ((nil :: nil :: w_c :: nil), (lp_one :: nil :: nil :: nil))
  | _ => ((nil :: nil :: nil :: nil), (nil :: nil :: nil :: nil))
  end.

(* f = 1 - 2 M / r + Q^2 / r^2 *)
Definition f_poly : lp :=
  lp_of (RAdd (RSub (RZ 1) (RDiv (RMul (RZ 2) (RO 1)) (RA 0)))
              (RDiv (RPow (RO 2) 2) (RPow (RA 0) 2))).

Definition rels : list (nat * lp) := (1%nat, f_poly) :: nil.

(* the Einstein tensor in coordinates: Q^2 / r^4 times f, - 1 / f, r^2 / w, r^2 w on the diagonal *)
Definition Gx (a b : nat) : rx :=
  match a, b with
  | 0%nat, 0%nat => RDiv (RMul (RA 1) (RPow (RO 2) 2)) (RPow (RA 0) 4)
  | 1%nat, 1%nat => RNeg (RDiv (RPow (RO 2) 2) (RMul (RA 1) (RPow (RA 0) 4)))
  | 2%nat, 2%nat => RDiv (RPow (RO 2) 2) (RMul (RPow (RA 0) 2) (RA 2))
  | 3%nat, 3%nat => RDiv (RMul (RPow (RO 2) 2) (RA 2)) (RPow (RA 0) 2)
  | _, _ => RZ 0
  end.

Definition target (a b : nat) : lp := lp_of (Gx a b).
Definition frames_t : list ((nat -> lp) * (nat -> lp) * lp) := frame_grid cb cb target.

Lemma check : curv_check (same_rel rels 2) g_t gi_t rules_t frames_t = true.
Proof. vm_compute. reflexivity. Qed.

Definition einstein (A O : list R) (va vb : nat -> lp) : R :=
  along (fun a b => lev A O (g_t a b)) (fun a b => lev A O (gi_t a b))
    (fun a b k => lev A O (jet1 g_t rules_t a b k)) (fun a b k l => lev A O (jet2 g_t rules_t a b k l))
    (fun a => lev A O (va a)) (fun b => lev A O (vb b)).

Definition G_value (r f w Q : R) (a b : nat) : R :=
  if Nat.eqb a b then
    match a with
    | 0%nat => f * Q ^ 2 / r ^ 4
    | 1%nat => - (Q ^ 2 / (f * r ^ 4))
    | 2%nat => Q ^ 2 / (r ^ 2 * w)
    | _ => Q ^ 2 * w / r ^ 2
    end
  else 0.

Theorem einstein_coords (r f w c M Q : R) : r <> 0 -> f <> 0 -> w <> 0 -> c ^ 2 = 1 - w ->
  f = 1 - 2 * M / r + Q ^ 2 / r ^ 2 -> forall a b, (a < 4)%nat -> (b < 4)%nat ->
  einstein (r :: f :: w :: nil) (c :: M :: Q :: nil) (cb a) (cb b) = G_value r f w Q a b.
Proof.
  intros Hr Hf Hw Hcw Hfr a b Ha Hb.
  assert (HA : List.Forall (fun x => x <> 0) (r :: f :: w :: nil)) by (repeat constructor; assumption).
  assert (Hc : nth 0 (c :: M :: Q :: nil) 1 ^ 2 = 1 - nth 2 (r :: f :: w :: nil) 1) by exact Hcw.
  assert (Hrel : rels_hold (r :: f :: w :: nil) (c :: M :: Q :: nil) rels).
  { intros kP [<- | []]. cbn [fst snd nth]. unfold f_poly.
    erewrite lev_lp_of; [| exact HA | reflexivity]. cbn [rx_eval nth]. rewrite Hfr. field. exact Hr. }
  unfold einstein.
  rewrite (proj2 (curv_check_correct (same_rel rels 2) (lev (r :: f :: w :: nil) (c :: M :: Q :: nil)) _ _
                    g_t gi_t rules_t frames_t HA (same_rel_correct _ _ rels 2 HA Hc Hrel) check)
             _ _ _ (in_frame_grid cb cb target a b Ha Hb)).
  destruct a as [| [| [| [| a]]]]; [| | | | lia]; destruct b as [| [| [| [| b]]]]; try lia;
    unfold target, G_value; (erewrite lev_lp_of; [| exact HA | reflexivity]);
    cbn [Nat.eqb rx_eval nth]; try reflexivity; field; repeat split; assumption.
Qed.

(* the variables as functions of x = (t, r, c, ph) on the static domain r > 0, f(r) > 0, -1 < c < 1 *)
Definition fval (M Q : R) (x : nat -> R) : R := 1 - 2 * M / x 1%nat + Q ^ 2 / x 1%nat ^ 2.
Definition wval (x : nat -> R) : R := 1 - x 2%nat ^ 2.
Definition FA (M Q : R) : list ((nat -> R) -> R) := ((fun x => x 1%nat) :: fval M Q :: wval :: nil)%list.
Definition FO (M Q : R) : list ((nat -> R) -> R) := ((fun x => x 2%nat) :: (fun _ => M) :: (fun _ => Q) :: nil)%list.
Definition marks : list bool := (true :: true :: true :: nil)%list.
Definition Dom (M Q : R) (x : nat -> R) : Prop := 0 < x 1%nat /\ 0 < fval M Q x /\ -1 < x 2%nat < 1.

(* sufficient conditions for f(r) > 0: outside the outer horizon, overcharged, or r > 2 |M| *)
Lemma f_outer_horizon M Q r : Q ^ 2 <= M ^ 2 -> 0 < r -> M + sqrt (M ^ 2 - Q ^ 2) < r ->
  0 < 1 - 2 * M / r + Q ^ 2 / r ^ 2.
Proof.
  intros HQM Hr Hrh. pose proof (sqrt_pos (M ^ 2 - Q ^ 2)) as Hs0.
  pose proof (sqrt_sqrt (M ^ 2 - Q ^ 2) ltac:(lra)) as Hs2.
  assert (E : (r - M - sqrt (M ^ 2 - Q ^ 2)) * (r - M + sqrt (M ^ 2 - Q ^ 2)) = (r - M) ^ 2 - (M ^ 2 - Q ^ 2))
    by (transitivity ((r - M) ^ 2 - sqrt (M ^ 2 - Q ^ 2) * sqrt (M ^ 2 - Q ^ 2)); [ring | rewrite Hs2; reflexivity]).
  replace (1 - 2 * M / r + Q ^ 2 / r ^ 2)
    with ((r - M - sqrt (M ^ 2 - Q ^ 2)) * (r - M + sqrt (M ^ 2 - Q ^ 2)) / r ^ 2)
    by (rewrite E; field; lra).
  apply Rdiv_lt_0_compat; [apply Rmult_lt_0_compat; lra | apply pow_lt, Hr].
Qed.

Lemma f_superextremal M Q r : M ^ 2 < Q ^ 2 -> 0 < r -> 0 < 1 - 2 * M / r + Q ^ 2 / r ^ 2.
Proof.
  intros HMQ Hr. pose proof (pow2_ge_0 (r - M)).
  replace (1 - 2 * M / r + Q ^ 2 / r ^ 2) with (((r - M) ^ 2 + (Q ^ 2 - M ^ 2)) / r ^ 2) by (field; lra).
  apply Rdiv_lt_0_compat; [lra | apply pow_lt, Hr].
Qed.

Lemma f_positive M Q r : 2 * Rabs M < r -> 0 < r /\ 0 < 1 - 2 * M / r + Q ^ 2 / r ^ 2.
Proof.
  intros H1. pose proof (Rabs_pos M). pose proof (Rle_abs M). pose proof (pow2_ge_0 Q).
  assert (Hr : 0 < r) by lra. split; [exact Hr |].
  replace (1 - 2 * M / r + Q ^ 2 / r ^ 2) with (((r - 2 * M) * r + Q ^ 2) / r ^ 2) by (field; lra).
  assert (0 < (r - 2 * M) * r) by (apply Rmult_lt_0_compat; lra).
  apply Rdiv_lt_0_compat; [lra | apply pow_lt, Hr].
Qed.

Lemma ok_t : metric_ok marks marks 3 3 g_t rules_t = true.
Proof. vm_compute. reflexivity. Qed.

Lemma fval_locally M Q r : 0 < r -> 0 < 1 - 2 * M / r + Q ^ 2 / r ^ 2 ->
  locally r (fun t => 0 < 1 - 2 * M / t + Q ^ 2 / t ^ 2).
Proof.
  intros Hr Hf. set (p := fun t : R => t ^ 2 - 2 * M * t + Q ^ 2).
  assert (Hpr : 0 < p r).
  { replace (p r) with (r ^ 2 * (1 - 2 * M / r + Q ^ 2 / r ^ 2)) by (unfold p; field; lra).
    apply Rmult_lt_0_compat; [apply pow_lt, Hr | exact Hf]. }
  assert (Hcp : continuous p r).
  { apply (ex_derive_continuous (K := R_AbsRing) (V := R_NormedModule) p r).
    exists (2 * r - 2 * M). unfold p. auto_derive; [repeat split | ring]. }
  apply (filter_imp (fun t => 0 < t /\ 0 < p t)).
  - intros t [Ht Hpt].
    replace (1 - 2 * M / t + Q ^ 2 / t ^ 2) with (p t / t ^ 2) by (unfold p; field; lra).
    apply Rdiv_lt_0_compat; [exact Hpt | apply pow_lt, Ht].
  - apply filter_and; [apply open_gt, Hr | exact (Hcp (fun y => 0 < y) (open_gt 0 (p r) Hpr))].
Qed.

Lemma rules_ok M Q : rules_hold (FA M Q) (FO M Q) marks marks rules_t (Dom M Q).
Proof.
  split; [| split; [| split]].
  - intros x l (Hr & Hf & Hc1 & Hc2). destruct l as [| [| [| [| l]]]]; unfold Dom, fval, upd; cbn [Nat.eqb].
    + apply filter_forall; intros t; repeat split; assumption.
    + apply filter_and; [apply open_gt, Hr |].
      apply filter_and; [exact (fval_locally M Q (x 1%nat) Hr Hf) | apply filter_forall; intros t; split; assumption].
    + apply filter_and; [apply filter_forall; intros t; exact Hr |].
      apply filter_and; [apply filter_forall; intros t; exact Hf |].
      apply filter_and; [apply open_gt; exact Hc1 | apply open_lt; exact Hc2].
    + apply filter_forall; intros t; repeat split; assumption.
    + apply filter_forall; intros t; repeat split; assumption.
  - intros x (Hr & Hf & Hc1 & Hc2). cbn [nacelle.at_point map FA]. unfold wval. repeat constructor; nra.
  - intros x k i (Hr & Hf & Hc1 & Hc2) Hi _. cbn [length FA] in Hi.
    assert (HA : List.Forall (fun v => v <> 0) (nacelle.at_point (FA M Q) x))
      by (cbn [nacelle.at_point map FA]; unfold wval; repeat constructor; nra).
    destruct i as [| [| [| i]]]; [| | | lia]; destruct k as [| [| [| [| k]]]];
      cbn [nth FA FO rules_t fst snd]; unfold fval, wval; cbn [upd Nat.eqb];
      try solve [cbn [lev]; auto_derive; [repeat split; try nra | field; repeat split; try nra]].
    + rewrite lev_one. auto_derive; [repeat split | ring].
    + unfold f_r. erewrite lev_lp_of; [| exact HA | reflexivity].
      cbn [nacelle.at_point map FA FO rx_eval nth].
      auto_derive; [repeat split; try nra | field; repeat split; try nra].
    + unfold w_c. erewrite lev_lp_of; [| exact HA | reflexivity].
      cbn [nacelle.at_point map FA FO rx_eval nth]. auto_derive; [repeat split | ring].
  - intros x k j (Hr & Hf & Hc1 & Hc2) Hj _. cbn [length FO] in Hj.
    destruct j as [| [| [| j]]]; [| | | lia]; destruct k as [| [| [| [| k]]]];
      cbn [nth FA FO rules_t fst snd upd Nat.eqb nacelle.at_point map]; rewrite ?lev_one; cbn [lev];
      (auto_derive; [repeat split | ring]).
Qed.

Lemma at_nonzero M Q x : Dom M Q x -> List.Forall (fun v => v <> 0) (nacelle.at_point (FA M Q) x).
Proof. intros Hx. destruct (rules_ok M Q) as [_ [Hnz _]]. exact (Hnz x Hx). Qed.

(* the metric, its inverse and the Einstein tensor at x in coordinates *)
Definition gR (M Q : R) (x : nat -> R) (i j : nat) : R :=
  lev (nacelle.at_point (FA M Q) x) (nacelle.at_point (FO M Q) x) (g_t i j).
Definition giR (M Q : R) (x : nat -> R) (i j : nat) : R :=
  lev (nacelle.at_point (FA M Q) x) (nacelle.at_point (FO M Q) x) (gi_t i j).
Definition GR (M Q : R) (x : nat -> R) (i j : nat) : R := einstein_at g_t gi_t (FA M Q) (FO M Q) x (cb i) (cb j).

Theorem inverse_at M Q x a b : Dom M Q x -> (a < 4)%nat -> (b < 4)%nat ->
  sum4 (fun k => gR M Q x a k * giR M Q x k b) = if Nat.eqb a b then 1 else 0.
Proof.
  intros Hx Ha Hb. pose proof (at_nonzero M Q x Hx) as HA. destruct Hx as (Hr & _).
  assert (Hc : nth 0 (nacelle.at_point (FO M Q) x) 1 ^ 2 = 1 - nth 2 (nacelle.at_point (FA M Q) x) 1)
    by (cbn [nacelle.at_point map FA FO nth]; unfold wval; ring).
  assert (Hrel : rels_hold (nacelle.at_point (FA M Q) x) (nacelle.at_point (FO M Q) x) rels).
  { intros kP [<- | []]. cbn [fst snd]. unfold f_poly. erewrite lev_lp_of; [| exact HA | reflexivity].
    cbn [nacelle.at_point map FA FO rx_eval nth]. unfold fval. field. lra. }
  exact (proj1 (curv_check_correct (same_rel rels 2)
                  (lev (nacelle.at_point (FA M Q) x) (nacelle.at_point (FO M Q) x)) _ _ g_t gi_t rules_t frames_t
                  HA (same_rel_correct _ _ rels 2 HA Hc Hrel) check) a b Ha Hb).
Qed.

Theorem einstein_partials M Q x a b : Dom M Q x -> (a < 4)%nat -> (b < 4)%nat ->
  GR M Q x a b = G_value (x 1%nat) (fval M Q x) (wval x) Q a b.
Proof.
  intros Hx Ha Hb. unfold GR.
  rewrite (einstein_at_formal _ _ _ _ _ _ g_t gi_t (cb a) (cb b) x (rules_ok M Q) Hx ok_t).
  destruct Hx as (Hr & Hf & Hc1 & Hc2). cbn [nacelle.at_point map FA FO].
  apply (einstein_coords _ _ _ _ M); first [exact Ha | exact Hb | reflexivity | unfold wval; ring | (intro; unfold wval in *; nra)].
Qed.

(* the static observer's frame e_t / sqrt f, sqrt f e_r, sqrt w e_c / r and e_ph / (r sqrt w), and the Coulomb field *)
Definition efr (M Q : R) (x : nat -> R) (a : nat) : nat -> R := fun i =>
  if Nat.eqb i a then
    match a with
    | 0%nat => / sqrt (fval M Q x)
    | 1%nat => sqrt (fval M Q x)
    | 2%nat => sqrt (wval x) / x 1%nat
    | _ => / (x 1%nat * sqrt (wval x))
    end
  else 0.

Definition Fc (Q : R) (x : nat -> R) (a b : nat) : R :=
  match a, b with 1%nat, 0%nat => Q / x 1%nat ^ 2 | 0%nat, 1%nat => - (Q / x 1%nat ^ 2) | _, _ => 0 end.

Ltac roots M Q x Hx :=
  pose proof (at_nonzero M Q x Hx) as HA;
  destruct Hx as (Hr & HF & Hc1 & Hc2);
  let HW := fresh "HW" in assert (HW : 0 < wval x) by (unfold wval; nra);
  let EF := fresh "EF" in let EW := fresh "EW" in let PF := fresh "PF" in let PW := fresh "PW" in
  pose proof (sqrt_sqrt _ (Rlt_le _ _ HF)) as EF; pose proof (sqrt_lt_R0 _ HF) as PF;
  pose proof (sqrt_sqrt _ (Rlt_le _ _ HW)) as EW; pose proof (sqrt_lt_R0 _ HW) as PW;
  set (sF := sqrt (fval M Q x)) in *; set (sW := sqrt (wval x)) in *;
  clearbody sF sW; set (F := fval M Q x) in *; set (W := wval x) in *; clearbody F W.

Lemma gR_eval M Q x i j : Dom M Q x -> (i < 4)%nat -> (j < 4)%nat ->
  gR M Q x i j = rx_eval (nacelle.at_point (FA M Q) x) (nacelle.at_point (FO M Q) x) (gx i j).
Proof.
  intros Hx Hi Hj. unfold gR, g_t. pose proof (at_nonzero M Q x Hx) as HA.
  destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia;
    (eapply lev_lp_of; [exact HA | reflexivity]).
Qed.

Lemma giR_eval M Q x i j : Dom M Q x -> (i < 4)%nat -> (j < 4)%nat ->
  giR M Q x i j = rx_eval (nacelle.at_point (FA M Q) x) (nacelle.at_point (FO M Q) x) (gix i j).
Proof.
  intros Hx Hi Hj. unfold giR, gi_t. pose proof (at_nonzero M Q x Hx) as HA.
  destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia;
    (eapply lev_lp_of; [exact HA | reflexivity]).
Qed.

Theorem frame_orthonormal M Q x a b : Dom M Q x -> (a < 4)%nat -> (b < 4)%nat ->
  bil (gR M Q x) (efr M Q x a) (efr M Q x b) = if Nat.eqb a b then (if Nat.eqb a 0 then -1 else 1) else 0.
Proof.
  intros Hx Ha Hb. unfold bil, sum4. rewrite !(gR_eval M Q x) by first [exact Hx | lia].
  unfold efr. cbn [nacelle.at_point map FA FO]. roots M Q x Hx.
  destruct a as [| [| [| [| a]]]]; [| | | | lia]; destruct b as [| [| [| [| b]]]]; try lia;
    cbn [Nat.eqb gx rx_eval nth]; rewrite <- ?EF, <- ?EW; field; repeat split; (intro; nra).
Qed.

Lemma frame_einstein M Q x a b : Dom M Q x -> (a < 4)%nat -> (b < 4)%nat ->
  bil (GR M Q x) (efr M Q x a) (efr M Q x b) = 2 * maxwellT (Q / x 1%nat ^ 2) 0 0 0 0 0 a b.
Proof.
  intros Hx Ha Hb. unfold bil, sum4. rewrite !(einstein_partials M Q x _ _ Hx) by lia.
  unfold efr. roots M Q x Hx.
  destruct a as [| [| [| [| a]]]]; [| | | | lia]; destruct b as [| [| [| [| b]]]]; try lia;
    cbn [Nat.eqb]; unfold G_value, maxwellT, mE, mP, u, E2, B2, P1, P2, P3; cbn [Nat.eqb];
    rewrite <- ?EF, <- ?EW; field; repeat split; (intro; nra).
Qed.

Lemma frame_field M Q x c d : Dom M Q x -> (c < 4)%nat -> (d < 4)%nat ->
  bil (Fc Q x) (efr M Q x c) (efr M Q x d) = Fof (Q / x 1%nat ^ 2) 0 0 0 0 0 c d.
Proof.
  intros Hx Hc Hd. unfold bil, sum4, efr, Fc. roots M Q x Hx.
  destruct c as [| [| [| [| c]]]]; [| | | | lia]; destruct d as [| [| [| [| d]]]]; try lia;
    cbn [Nat.eqb Fof]; rewrite <- ?EF, <- ?EW; field; repeat split; (intro; nra).
Qed.

(* the Einstein tensor of the metric's own partial derivatives is, on the static observer's orthonormal frame,
   8 pi times the stress tensor maxwell_of / (4 pi) of the Coulomb field on that frame *)
Theorem einstein_maxwell M Q x a b : Dom M Q x -> (a < 4)%nat -> (b < 4)%nat ->
  bil (GR M Q x) (efr M Q x a) (efr M Q x b)
  = 8 * PI * (maxwell_of (fun c d => bil (Fc Q x) (efr M Q x c) (efr M Q x d)) a b / (4 * PI)).
Proof.
  intros Hx Ha Hb.
  rewrite (maxwell_of_ext _ (Fof (Q / x 1%nat ^ 2) 0 0 0 0 0) a b)
    by first [assumption | (intros c d Hc Hd; apply frame_field; assumption)].
  rewrite maxwell_of_fields by assumption. rewrite frame_einstein by assumption.
  field. apply PI_neq0.
Qed.

Theorem rn_all_conditions M Q x : Dom M Q x ->
  all_conditions (fun a b => bil (GR M Q x) (efr M Q x a) (efr M Q x b)).
Proof.
  intros Hx. apply (all_conditions_ext (fun a b => 2 * maxwellT (Q / x 1%nat ^ 2) 0 0 0 0 0 a b)).
  - intros a b Ha Hb. symmetry. apply frame_einstein; assumption.
  - apply all_conditions_scale; [lra | apply maxwell_all_conditions].
Qed.

(* Maxwell's equations for the Coulomb field on this metric *)
Definition det3g (m : nat -> nat -> R) (r0 r1 r2 c0 c1 c2 : nat) : R :=
  m r0 c0 * (m r1 c1 * m r2 c2 - m r1 c2 * m r2 c1)
  - m r0 c1 * (m r1 c0 * m r2 c2 - m r1 c2 * m r2 c0)
  + m r0 c2 * (m r1 c0 * m r2 c1 - m r1 c1 * m r2 c0).
Definition det4 (m : nat -> nat -> R) : R :=
  m 0%nat 0%nat * det3g m 1 2 3 1 2 3 - m 0%nat 1%nat * det3g m 1 2 3 0 2 3
  + m 0%nat 2%nat * det3g m 1 2 3 0 1 3 - m 0%nat 3%nat * det3g m 1 2 3 0 1 2.
Definition vol (M Q : R) (y : nat -> R) : R := sqrt (- det4 (gR M Q y)).
Definition Fup (M Q : R) (y : nat -> R) (a b : nat) : R :=
  sum4 (fun c => sum4 (fun d => giR M Q y a c * giR M Q y b d * Fc Q y c d)).
Definition cQ (Q : R) (a b : nat) : R := match a, b with 1%nat, 0%nat => - Q | 0%nat, 1%nat => Q | _, _ => 0 end.

Lemma det_rn M Q y : Dom M Q y -> det4 (gR M Q y) = - y 1%nat ^ 4.
Proof.
  intros Hy. unfold det4, det3g. rewrite !(gR_eval M Q y) by first [exact Hy | lia].
  cbn [nacelle.at_point map FA FO gx rx_eval nth]. roots M Q y Hy. field; repeat split; (intro; nra).
Qed.

Lemma vol_rn M Q y : Dom M Q y -> vol M Q y = y 1%nat ^ 2.
Proof.
  intros Hy. unfold vol. rewrite det_rn by exact Hy.
  replace (- - y 1%nat ^ 4) with ((y 1%nat ^ 2) ^ 2) by ring. apply sqrt_pow2, pow2_ge_0.
Qed.

Lemma density_const M Q y a b : Dom M Q y -> (a < 4)%nat -> (b < 4)%nat -> vol M Q y * Fup M Q y a b = cQ Q a b.
Proof.
  intros Hy Ha Hb. rewrite vol_rn by exact Hy. unfold Fup, sum4, Fc.
  rewrite !(giR_eval M Q y) by first [exact Hy | lia].
  cbn [nacelle.at_point map FA FO]. roots M Q y Hy.
  destruct a as [| [| [| [| a]]]]; [| | | | lia]; destruct b as [| [| [| [| b]]]]; try lia;
    cbn [gix cQ rx_eval nth]; field; repeat split; (intro; nra).
Qed.

Lemma flux_derive M Q x a b : Dom M Q x -> (a < 4)%nat -> (b < 4)%nat ->
  Derive (fun t => vol M Q (upd x a t) * Fup M Q (upd x a t) a b) (x a) = 0.
Proof.
  intros Hx Ha Hb. apply is_derive_unique.
  apply (is_derive_ext_loc (fun _ => cQ Q a b)); [| apply (is_derive_const (cQ Q a b))].
  destruct (rules_ok M Q) as [Hopen _].
  apply (filter_imp (fun t => Dom M Q (upd x a t))); [| exact (Hopen x a Hx)].
  intros t Ht. symmetry. apply density_const; assumption.
Qed.

Theorem maxwell_gauss M Q x b : Dom M Q x -> (b < 4)%nat ->
  sum4 (fun a => Derive (fun t => vol M Q (upd x a t) * Fup M Q (upd x a t) a b) (x a)) = 0.
Proof.
  intros Hx Hb. unfold sum4.
  rewrite (flux_derive M Q x 0 b), (flux_derive M Q x 1 b), (flux_derive M Q x 2 b), (flux_derive M Q x 3 b)
    by first [exact Hx | exact Hb | lia]. ring.
Qed.

Definition dFc (Q : R) (x : nat -> R) (m n : nat) : R :=
  match m, n with 1%nat, 0%nat => -2 * Q / x 1%nat ^ 3 | 0%nat, 1%nat => 2 * Q / x 1%nat ^ 3 | _, _ => 0 end.

Lemma Fc_partial Q x l m n : 0 < x 1%nat ->
  Derive (fun t => Fc Q (upd x l t) m n) (x l) = if Nat.eqb l 1 then dFc Q x m n else 0.
Proof.
  intros Hr. destruct (Nat.eqb_spec l 1) as [-> | Hl].
  - destruct m as [| [| m]]; destruct n as [| [| n]]; unfold Fc, dFc, upd; cbn [Nat.eqb];
      try (apply is_derive_unique; apply (is_derive_const 0));
      apply is_derive_unique; auto_derive; first [ (intro; nra) | field; (intro; nra) ].
  - replace (fun t => Fc Q (upd x l t) m n) with (fun _ : R => Fc Q x m n).
    + apply is_derive_unique, (is_derive_const (Fc Q x m n)).
    + apply functional_extensionality. intros t. unfold Fc, upd.
      destruct (Nat.eqb_spec 1 l) as [E | _]; [lia | reflexivity].
Qed.

Theorem maxwell_closed Q x l m n : 0 < x 1%nat -> (l < 4)%nat -> (m < 4)%nat -> (n < 4)%nat ->
  Derive (fun t => Fc Q (upd x l t) m n) (x l) + Derive (fun t => Fc Q (upd x m t) n l) (x m)
  + Derive (fun t => Fc Q (upd x n t) l m) (x n) = 0.
Proof.
  intros Hr Hl Hm Hn. rewrite !Fc_partial by exact Hr.
  destruct l as [| [| [| [| l]]]]; [| | | | lia]; destruct m as [| [| [| [| m]]]]; try lia;
    destruct n as [| [| [| [| n]]]]; try lia; cbn [Nat.eqb dFc]; unfold Rdiv; ring.
Qed.

(* Reissner-Nordstrom is an electrovacuum across the entire static domain f(r) > 0: giR is the inverse of gR, the
   Einstein tensor of the metric's own partial derivatives is 8 pi times the stress tensor of the Coulomb field,
   both of Maxwell's equations hold, and all four energy conditions hold for every observer *)
Corollary rn_electrovacuum M Q x : Dom M Q x ->
  (forall a b, (a < 4)%nat -> (b < 4)%nat ->
     sum4 (fun k => gR M Q x a k * giR M Q x k b) = if Nat.eqb a b then 1 else 0) /\
  (forall a b, (a < 4)%nat -> (b < 4)%nat ->
     bil (gR M Q x) (efr M Q x a) (efr M Q x b) = if Nat.eqb a b then (if Nat.eqb a 0 then -1 else 1) else 0) /\
  (forall a b, (a < 4)%nat -> (b < 4)%nat ->
     bil (GR M Q x) (efr M Q x a) (efr M Q x b)
     = 8 * PI * (maxwell_of (fun c d => bil (Fc Q x) (efr M Q x c) (efr M Q x d)) a b / (4 * PI))) /\
  (forall l m n, (l < 4)%nat -> (m < 4)%nat -> (n < 4)%nat ->
     Derive (fun t => Fc Q (upd x l t) m n) (x l) + Derive (fun t => Fc Q (upd x m t) n l) (x m)
     + Derive (fun t => Fc Q (upd x n t) l m) (x n) = 0) /\
  (forall b, (b < 4)%nat -> sum4 (fun a => Derive (fun t => vol M Q (upd x a t) * Fup M Q (upd x a t) a b) (x a)) = 0) /\
  all_conditions (fun a b => bil (GR M Q x) (efr M Q x a) (efr M Q x b)).
Proof.
  intros Hx. assert (Hr : 0 < x 1%nat) by (destruct Hx as (H & _); exact H).
  split; [intros; apply inverse_at; assumption |].
  split; [intros; apply frame_orthonormal; assumption |].
  split; [intros; apply einstein_maxwell; assumption |].
  split; [intros; apply maxwell_closed; assumption |].
  split; [intros; apply maxwell_gauss; assumption |].
  apply rn_all_conditions, Hx.
Qed.

End ReissnerNordstrom.

(* 5. Goedel's universe in (tau, r, ph, y), tau = sqrt 2 times Goedel's t:
   ds^2 = 4 a^2 (- dtau^2 / 2 + dr^2 + dy^2 + (sinh^2 r - sinh^4 r) dph^2 - 2 sinh^2 r dph dtau).
   The atoms are a, q = e^r, N = q^2 - 1 and P = q^2 + 1, the last two bound by relations, with no other variables,
   and sinh^2 r = (q^2 - 2 + q^-2) / 4. *)
Module Godel.

#[local] Arguments exp : simpl never.

Definition a2 : rx := RPow (RA 0) 2.
Definition s2 : rx := RDiv (RAdd (RSub (RPow (RA 1) 2) (RZ 2)) (RPow (RInv (RA 1)) 2)) (RZ 4).

Definition gx (i j : nat) : rx :=
  match i, j with
  | 0%nat, 0%nat => RMul (RZ (-2)) a2
  | 1%nat, 1%nat => RMul (RZ 4) a2
  | 2%nat, 2%nat => RMul (RMul (RZ 4) a2) (RSub s2 (RPow s2 2))
  | 3%nat, 3%nat => RMul (RZ 4) a2
  | 0%nat, 2%nat => RMul (RMul (RZ (-4)) a2) s2
  | 2%nat, 0%nat => RMul (RMul (RZ (-4)) a2) s2
  | _, _ => RZ 0
  end.

Definition gix (i j : nat) : rx :=
  match i, j with
  | 0%nat, 0%nat => RDiv (RAdd (RSub (RPow (RA 1) 4) (RMul (RZ 6) (RPow (RA 1) 2))) (RZ 1))
                         (RMul (RZ 2) (RMul a2 (RPow (RA 3) 2)))
  | 0%nat, 2%nat => RDiv (RMul (RZ (-2)) (RPow (RA 1) 2)) (RMul a2 (RPow (RA 3) 2))
  | 2%nat, 0%nat => RDiv (RMul (RZ (-2)) (RPow (RA 1) 2)) (RMul a2 (RPow (RA 3) 2))
  | 2%nat, 2%nat => RDiv (RMul (RZ 4) (RPow (RA 1) 4)) (RMul a2 (RMul (RPow (RA 2) 2) (RPow (RA 3) 2)))
  | 1%nat, 1%nat => RInv (RMul (RZ 4) a2)
  | 3%nat, 3%nat => RInv (RMul (RZ 4) a2)
  | _, _ => RZ 0
  end.

(* the Einstein tensor in coordinates: G_tau,tau = 1, G_tau,ph = 2 sinh^2 r, G_rr = G_yy = 2 and
   G_ph,ph = 6 sinh^4 r + 2 sinh^2 r *)
Definition Gx (i j : nat) : rx :=
  match i, j with
  | 0%nat, 0%nat => RZ 1
  | 1%nat, 1%nat => RZ 2
  | 3%nat, 3%nat => RZ 2
  | 2%nat, 2%nat => RAdd (RMul (RZ 6) (RPow s2 2)) (RMul (RZ 2) s2)
  | 0%nat, 2%nat => RMul (RZ 2) s2
  | 2%nat, 0%nat => RMul (RZ 2) s2
  | _, _ => RZ 0
  end.

Definition g_t (i j : nat) : lp := lp_of (gx i j).
Definition gi_t (i j : nat) : lp := lp_of (gix i j).

(* d q / d r = q and d N / d r = d P / d r = 2 q^2 *)
Definition lq : lp := lp_of (RA 1).
Definition l2q2 : lp := lp_of (RMul (RZ 2) (RPow (RA 1) 2)).
Definition rules_t (k : nat) : list lp * list lp :=
  match k with
  | 1%nat => ((nil :: lq :: l2q2 :: l2q2 :: nil), nil)
  | _ => ((nil :: nil :: nil :: nil :: nil), nil)
  end.

(* N = q^2 - 1 and P = q^2 + 1 *)
Definition lN : lp := lp_of (RSub (RPow (RA 1) 2) (RZ 1)).
Definition lP : lp := lp_of (RAdd (RPow (RA 1) 2) (RZ 1)).
Definition rels : list (nat * lp) := (2%nat, lN) :: (3%nat, lP) :: nil.

Definition frames_t : list ((nat -> lp) * (nat -> lp) * lp) := frame_grid cb cb (fun i j => lp_of (Gx i j)).

Lemma inverse : inv_check (same_rel0 rels) g_t gi_t = true.
Proof. vm_compute. reflexivity. Qed.

Lemma check : curv_frames (same_rel0 rels) g_t gi_t rules_t frames_t = true.
Proof. vm_compute. reflexivity. Qed.

Definition FA (a : R) : list ((nat -> R) -> R) :=
  ((fun _ => a) :: (fun x => exp (x 1%nat)) :: (fun x => exp (x 1%nat) ^ 2 - 1) :: (fun x => exp (x 1%nat) ^ 2 + 1)
   :: nil)%list.
Definition FO : list ((nat -> R) -> R) := nil.
Definition marksA : list bool := (true :: true :: true :: true :: nil)%list.
Definition Dom (a : R) (x : nat -> R) : Prop := 0 < a /\ 0 < x 1%nat.

Lemma ok_t : metric_ok marksA nil 4 0 g_t rules_t = true.
Proof. vm_compute. reflexivity. Qed.

Lemma rules_ok a : rules_hold (FA a) FO marksA nil rules_t (Dom a).
Proof.
  split; [| split; [| split]].
  - intros x l (Ha & Hr). destruct l as [| [| l]]; unfold Dom, upd; cbn [Nat.eqb].
    + apply filter_forall; intros t; split; assumption.
    + apply filter_and; [apply filter_forall; intros t; exact Ha | apply open_gt; exact Hr].
    + apply filter_forall; intros t; split; assumption.
  - intros x (Ha & Hr). cbn [nacelle.at_point map FA]. pose proof (exp_gt_1 _ Hr). repeat constructor; nra.
  - intros x k i (Ha & Hr) Hi _. cbn [length FA] in Hi.
    assert (HA : List.Forall (fun v => v <> 0) (nacelle.at_point (FA a) x))
      by (cbn [nacelle.at_point map FA]; pose proof (exp_gt_1 _ Hr); repeat constructor; nra).
    destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct k as [| [| k]];
      cbn [nth FA rules_t fst snd upd Nat.eqb];
      try solve [cbn [lev]; auto_derive; [repeat split | ring]];
      unfold lq, l2q2; (erewrite lev_lp_of; [| exact HA | reflexivity]);
      cbn [nacelle.at_point map FA rx_eval nth]; (auto_derive; [repeat split | ring]).
  - intros x k j _ Hj. cbn [length FO] in Hj. lia.
Qed.

Lemma at_nonzero a x : Dom a x -> List.Forall (fun v => v <> 0) (nacelle.at_point (FA a) x).
Proof. intros Hx. destruct (rules_ok a) as [_ [Hnz _]]. exact (Hnz x Hx). Qed.

Lemma at_rels a x : Dom a x -> rels_hold (nacelle.at_point (FA a) x) nil rels.
Proof.
  intros Hx kP [<- | [<- | []]]; pose proof (at_nonzero a x Hx) as HA; cbn [fst snd];
    [unfold lN | unfold lP]; (erewrite lev_lp_of; [| exact HA | reflexivity]);
    cbn [nacelle.at_point map FA rx_eval nth]; ring.
Qed.

Theorem einstein_partials a x i j : Dom a x -> (i < 4)%nat -> (j < 4)%nat ->
  einstein_at g_t gi_t (FA a) FO x (cb i) (cb j) = rx_eval (nacelle.at_point (FA a) x) nil (Gx i j).
Proof.
  intros Hx Hi Hj. rewrite (einstein_at_formal _ _ _ _ _ _ g_t gi_t (cb i) (cb j) x (rules_ok a) Hx ok_t).
  pose proof (at_nonzero a x Hx) as HA. change (nacelle.at_point FO x) with (@nil R).
  rewrite (curv_frames_correct (same_rel0 rels) (lev (nacelle.at_point (FA a) x) nil) _ nil g_t gi_t rules_t frames_t
    HA (same_rel0_correct _ nil rels HA (at_rels a x Hx)) check (cb i) (cb j) _
    (in_frame_grid cb cb (fun p q => lp_of (Gx p q)) i j Hi Hj)).
  destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia;
    (eapply lev_lp_of; [exact HA | reflexivity]).
Qed.

Theorem inverse_at a x i j : Dom a x -> (i < 4)%nat -> (j < 4)%nat ->
  sum4 (fun k => lev (nacelle.at_point (FA a) x) nil (g_t i k) * lev (nacelle.at_point (FA a) x) nil (gi_t k j))
  = if Nat.eqb i j then 1 else 0.
Proof.
  intros Hx Hi Hj. pose proof (at_nonzero a x Hx) as HA.
  exact (inv_check_correct (same_rel0 rels) _ nil g_t gi_t HA (same_rel0_correct _ nil rels HA (at_rels a x Hx))
           inverse i j Hi Hj).
Qed.

Definition gR (a : R) (x : nat -> R) (i j : nat) : R := lev (nacelle.at_point (FA a) x) nil (g_t i j).
Definition GR (a : R) (x : nat -> R) (i j : nat) : R := einstein_at g_t gi_t (FA a) FO x (cb i) (cb j).

Lemma gR_eval a x i j : Dom a x -> (i < 4)%nat -> (j < 4)%nat ->
  gR a x i j = rx_eval (nacelle.at_point (FA a) x) nil (gx i j).
Proof.
  intros Hx Hi Hj. unfold gR, g_t. pose proof (at_nonzero a x Hx) as HA.
  destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia;
    (eapply lev_lp_of; [exact HA | reflexivity]).
Qed.

(* the fluid's frame e0 = d_tau / (sqrt 2 a), e1 = d_r / (2 a), e2 = (d_ph - 2 sinh^2 r d_tau) / (2 a sinh r cosh r)
   and e3 = d_y / (2 a), written through q = e^r; ufr has d_tau / a in place of e0 *)
Definition ufr (a : R) (x : nat -> R) (k : nat) : nat -> R := fun i =>
  match k, i with
  | 0%nat, 0%nat => / a
  | 1%nat, 1%nat => / (2 * a)
  | 2%nat, 0%nat => - ((exp (x 1%nat) ^ 2 - 1) / (a * (exp (x 1%nat) ^ 2 + 1)))
  | 2%nat, 2%nat => 2 * exp (x 1%nat) ^ 2 / (a * (exp (x 1%nat) ^ 4 - 1))
  | 3%nat, 3%nat => / (2 * a)
  | _, _ => 0
  end.
Definition efr (a : R) (x : nat -> R) (k : nat) : nat -> R :=
  if Nat.eqb k 0 then (fun i => / sqrt 2 * ufr a x 0%nat i) else ufr a x k.

Ltac q_facts Hx :=
  destruct Hx as (Ha & Hr);
  let He := fresh "He" in pose proof (exp_gt_1 _ Hr) as He;
  let q := fresh "q" in set (q := exp _) in *; clearbody q;
  let H2 := fresh "H2" in let H4 := fresh "H4" in
  assert (H2 : 1 < q ^ 2) by nra; assert (H4 : 1 < q ^ 4) by nra.

Lemma ufr_gram a x k l : Dom a x -> (k < 4)%nat -> (l < 4)%nat ->
  bil (gR a x) (ufr a x k) (ufr a x l) = if Nat.eqb k l then (if Nat.eqb k 0 then -2 else 1) else 0.
Proof.
  intros Hx Hk Hl. unfold bil, sum4. rewrite !(gR_eval a x) by first [exact Hx | lia].
  unfold ufr. cbn [nacelle.at_point map FA]. q_facts Hx.
  destruct k as [| [| [| [| k]]]]; [| | | | lia]; destruct l as [| [| [| [| l]]]]; try lia;
    cbn [Nat.eqb gx rx_eval nth s2 a2]; field; repeat split; (intro; nra).
Qed.

Lemma ufr_einstein a x k l : Dom a x -> (k < 4)%nat -> (l < 4)%nat ->
  bil (GR a x) (ufr a x k) (ufr a x l) = if Nat.eqb k l then (if Nat.eqb k 0 then / a ^ 2 else / (2 * a ^ 2)) else 0.
Proof.
  intros Hx Hk Hl. unfold bil, sum4, GR. rewrite !(einstein_partials a x) by first [exact Hx | lia].
  unfold ufr. cbn [nacelle.at_point map FA]. q_facts Hx.
  destruct k as [| [| [| [| k]]]]; [| | | | lia]; destruct l as [| [| [| [| l]]]]; try lia;
    cbn [Nat.eqb Gx rx_eval nth s2 a2]; field; repeat split; (intro; nra).
Qed.

Lemma inv_sqrt2 : / sqrt 2 * / sqrt 2 = / 2.
Proof. rewrite <- Rinv_mult, sqrt_sqrt by lra. reflexivity. Qed.

Theorem frame_orthonormal a x k l : Dom a x -> (k < 4)%nat -> (l < 4)%nat ->
  bil (gR a x) (efr a x k) (efr a x l) = if Nat.eqb k l then (if Nat.eqb k 0 then -1 else 1) else 0.
Proof.
  intros Hx Hk Hl. pose proof inv_sqrt2 as E2.
  destruct k as [| [| [| [| k]]]]; [| | | | lia]; destruct l as [| [| [| [| l]]]]; try lia; unfold efr; cbn [Nat.eqb];
    rewrite ?(bil_scal_l (gR a x) (ufr a x 0%nat)), ?(bil_scal_r (gR a x) _ (ufr a x 0%nat));
    rewrite ufr_gram by first [exact Hx | lia]; cbn [Nat.eqb];
    first [ rewrite <- Rmult_assoc, E2; field | ring ].
Qed.

Theorem frame_einstein a x k l : Dom a x -> (k < 4)%nat -> (l < 4)%nat ->
  bil (GR a x) (efr a x k) (efr a x l) = if Nat.eqb k l then / (2 * a ^ 2) else 0.
Proof.
  intros Hx Hk Hl. pose proof inv_sqrt2 as E2. assert (Ha : 0 < a) by (destruct Hx; assumption).
  destruct k as [| [| [| [| k]]]]; [| | | | lia]; destruct l as [| [| [| [| l]]]]; try lia; unfold efr; cbn [Nat.eqb];
    rewrite ?(bil_scal_l (GR a x) (ufr a x 0%nat)), ?(bil_scal_r (GR a x) _ (ufr a x 0%nat));
    rewrite ufr_einstein by first [exact Hx | lia]; cbn [Nat.eqb];
    first [ rewrite <- Rmult_assoc, E2; field; repeat split; (intro; nra) | ring ].
Qed.

Theorem stiff_fluid a x k l : Dom a x -> (k < 4)%nat -> (l < 4)%nat ->
  bil (GR a x) (efr a x k) (efr a x l) = 8 * PI * (if Nat.eqb k l then / (16 * PI * a ^ 2) else 0).
Proof.
  intros Hx Hk Hl. rewrite frame_einstein by assumption. destruct Hx as (Ha & _).
  destruct (Nat.eqb k l); [field; repeat split; first [apply PI_neq0 | (intro; nra)] | ring].
Qed.

Theorem godel_all_conditions a x : Dom a x -> all_conditions (fun k l => bil (GR a x) (efr a x k) (efr a x l)).
Proof.
  intros Hx. apply (all_conditions_ext (fun k l => / (2 * a ^ 2) * (if Nat.eqb k l then 1 else 0))).
  - intros k l Hk Hl. rewrite frame_einstein by assumption. destruct (Nat.eqb k l); ring.
  - apply all_conditions_scale; [| apply all_conditions_identity].
    destruct Hx as (Ha & _). apply Rinv_0_lt_compat. nra.
Qed.

Lemma metric_ph a x i j t : gR a (upd x 2 t) i j = gR a x i j.
Proof. unfold gR. cbn [nacelle.at_point map FA upd Nat.eqb]. reflexivity. Qed.

Theorem circle_timelike a x : Dom a x -> 1 < sinh (x 1%nat) -> gR a x 2 2 < 0.
Proof.
  intros Hx Hs. rewrite gR_eval by first [exact Hx | lia]. destruct Hx as (Ha & Hr).
  assert (E : rx_eval (nacelle.at_point (FA a) x) nil (gx 2 2)
              = 4 * a ^ 2 * (sinh (x 1%nat) ^ 2 - sinh (x 1%nat) ^ 4)).
  { cbn [nacelle.at_point map FA gx rx_eval nth s2 a2]. unfold sinh. rewrite exp_Ropp.
    pose proof (exp_pos (x 1%nat)) as He. field. intro; lra. }
  rewrite E. set (S := sinh (x 1%nat)) in *.
  assert (H1 : 1 < S ^ 2) by nra. assert (0 < a ^ 2) by nra.
  assert (0 < S ^ 2 * (S ^ 2 - 1)) by (apply Rmult_lt_0_compat; lra). nra.
Qed.

Corollary time_machine a x : Dom a x ->
  (forall k l, (k < 4)%nat -> (l < 4)%nat ->
     bil (gR a x) (efr a x k) (efr a x l) = if Nat.eqb k l then (if Nat.eqb k 0 then -1 else 1) else 0) /\
  (forall k l, (k < 4)%nat -> (l < 4)%nat ->
     bil (GR a x) (efr a x k) (efr a x l) = 8 * PI * (if Nat.eqb k l then / (16 * PI * a ^ 2) else 0)) /\
  all_conditions (fun k l => bil (GR a x) (efr a x k) (efr a x l)) /\
  (1 < sinh (x 1%nat) -> forall t, gR a (upd x 2 t) 2 2 < 0).
Proof.
  intros Hx. split; [intros; apply frame_orthonormal; assumption |].
  split; [intros; apply stiff_fluid; assumption |].
  split; [apply godel_all_conditions, Hx |].
  intros Hs t. rewrite metric_ph. apply circle_timelike; assumption.
Qed.

End Godel.

(* 6. Inhomogeneous cylindrically symmetric Goedel-type spacetimes
   ds^2 = - (dt + H(r) dph)^2 + dr^2 + D(r)^2 dph^2 + dz^2, with D(r) > 0 and twice-differentiable profiles H, D.
   Atom D (RA 0) and variables H, H', H'', D', D'' (RO 0..4), with vorticity Om = H' / (2 D), radial vorticity
   derivative Om' = (H'' D - H' D') / (2 D^2) and K = D'' / D. *)
Module InhomogeneousGodel.

#[local] Arguments exp : simpl never.

Definition g_lp (i j : nat) : lp :=
  lp_of (match i, j with
         | 0%nat, 0%nat => RZ (-1)
         | 1%nat, 1%nat => RZ 1
         | 3%nat, 3%nat => RZ 1
         | 0%nat, 2%nat => RNeg (RO 0)
         | 2%nat, 0%nat => RNeg (RO 0)
         | 2%nat, 2%nat => RSub (RPow (RA 0) 2) (RPow (RO 0) 2)
         | _, _ => RZ 0
         end).

Definition gi_lp (i j : nat) : lp :=
  lp_of (match i, j with
         | 0%nat, 0%nat => RSub (RDiv (RPow (RO 0) 2) (RPow (RA 0) 2)) (RZ 1)
         | 0%nat, 2%nat => RNeg (RDiv (RO 0) (RPow (RA 0) 2))
         | 2%nat, 0%nat => RNeg (RDiv (RO 0) (RPow (RA 0) 2))
         | 2%nat, 2%nat => RInv (RPow (RA 0) 2)
         | 1%nat, 1%nat => RZ 1
         | 3%nat, 3%nat => RZ 1
         | _, _ => RZ 0
         end).

Definition flp (k i : nat) : lp :=
  lp_of (match k, i with
         | 0%nat, 0%nat => RZ 1
         | 1%nat, 1%nat => RZ 1
         | 2%nat, 0%nat => RNeg (RDiv (RO 0) (RA 0))
         | 2%nat, 2%nat => RInv (RA 0)
         | 3%nat, 3%nat => RZ 1
         | _, _ => RZ 0
         end).

Definition rules_t (k : nat) : list lp * list lp :=
  match k with
  | 1%nat => ((lp_of (RO 3) :: nil),
              (lp_of (RO 1) :: lp_of (RO 2) :: nil :: lp_of (RO 4) :: nil :: nil))
  | _ => ((nil :: nil), (nil :: nil :: nil :: nil :: nil :: nil))
  end.

Definition Omx : rx := RDiv (RO 1) (RMul (RZ 2) (RA 0)).
Definition Om1x : rx := RDiv (RSub (RMul (RO 2) (RA 0)) (RMul (RO 1) (RO 3))) (RMul (RZ 2) (RPow (RA 0) 2)).
Definition kapx : rx := RDiv (RO 4) (RA 0).
Definition rhox : rx := RSub (RMul (RZ 3) (RPow Omx 2)) kapx.

Definition Tx (k l : nat) : rx :=
  match k, l with
  | 0%nat, 0%nat => rhox
  | 0%nat, 2%nat => Om1x
  | 2%nat, 0%nat => Om1x
  | 1%nat, 1%nat => RPow Omx 2
  | 2%nat, 2%nat => RPow Omx 2
  | 3%nat, 3%nat => RSub kapx (RPow Omx 2)
  | _, _ => RZ 0
  end.

Definition Gx (i j : nat) : rx :=
  match i, j with
  | 0%nat, 0%nat => rhox
  | 0%nat, 2%nat => RAdd (RMul rhox (RO 0)) (RMul Om1x (RA 0))
  | 2%nat, 0%nat => RAdd (RMul rhox (RO 0)) (RMul Om1x (RA 0))
  | 1%nat, 1%nat => RPow Omx 2
  | 2%nat, 2%nat => RAdd (RAdd (RMul rhox (RPow (RO 0) 2))
                               (RMul (RZ 2) (RMul (RO 0) (RMul (RA 0) Om1x))))
                         (RMul (RPow Omx 2) (RPow (RA 0) 2))
  | 3%nat, 3%nat => RSub kapx (RPow Omx 2)
  | _, _ => RZ 0
  end.

Definition frames_t : list ((nat -> lp) * (nat -> lp) * lp) :=
  frame_grid flp flp (fun k l => lp_of (Tx k l)) ++ frame_grid cb cb (fun i j => lp_of (Gx i j)).

Lemma curv_ok :
  curv_check lp_eqb g_lp gi_lp rules_t frames_t = true /\
  metric_ok (true :: nil) (true :: true :: false :: true :: false :: nil) 1 5 g_lp rules_t = true.
Proof. split; vm_compute; reflexivity. Qed.

Definition gR (H D : R -> R) (x : nat -> R) (i j : nat) : R :=
  match i, j with
  | 0%nat, 0%nat => -1
  | 1%nat, 1%nat => 1
  | 3%nat, 3%nat => 1
  | 0%nat, 2%nat => - H (x 1%nat)
  | 2%nat, 0%nat => - H (x 1%nat)
  | 2%nat, 2%nat => D (x 1%nat) ^ 2 - H (x 1%nat) ^ 2
  | _, _ => 0
  end.

Definition giR (H D : R -> R) (x : nat -> R) (i j : nat) : R :=
  match i, j with
  | 0%nat, 0%nat => H (x 1%nat) ^ 2 / D (x 1%nat) ^ 2 - 1
  | 0%nat, 2%nat => - H (x 1%nat) / D (x 1%nat) ^ 2
  | 2%nat, 0%nat => - H (x 1%nat) / D (x 1%nat) ^ 2
  | 2%nat, 2%nat => / D (x 1%nat) ^ 2
  | 1%nat, 1%nat => 1
  | 3%nat, 3%nat => 1
  | _, _ => 0
  end.

Definition efr (H D : R -> R) (x : nat -> R) (k : nat) : nat -> R := fun i =>
  match k, i with
  | 0%nat, 0%nat => 1
  | 1%nat, 1%nat => 1
  | 2%nat, 0%nat => - H (x 1%nat) / D (x 1%nat)
  | 2%nat, 2%nat => / D (x 1%nat)
  | 3%nat, 3%nat => 1
  | _, _ => 0
  end.

Definition GR (H D : R -> R) (x : nat -> R) (i j : nat) : R :=
  Ein (gR H D x) (giR H D x)
    (fun a b m => Derive (fun t => gR H D (upd x m t) a b) (x m))
    (fun a b m n => Derive (fun t => Derive (fun t1 => gR H D (upd (upd x n t) m t1) a b) (upd x n t m)) (x n))
    i j.

Definition frameG (H D : R -> R) (x : nat -> R) (k l : nat) : R :=
  bil (GR H D x) (efr H D x k) (efr H D x l).

Definition Tval (w wp K : R) (k l : nat) : R :=
  match k, l with
  | 0%nat, 0%nat => 3 * w ^ 2 - K
  | 0%nat, 2%nat => wp
  | 2%nat, 0%nat => wp
  | 1%nat, 1%nat => w ^ 2
  | 2%nat, 2%nat => w ^ 2
  | 3%nat, 3%nat => K - w ^ 2
  | _, _ => 0
  end.

Definition Cval (H D w wp K : R) (i j : nat) : R :=
  match i, j with
  | 0%nat, 0%nat => 3 * w ^ 2 - K
  | 0%nat, 2%nat => (3 * w ^ 2 - K) * H + wp * D
  | 2%nat, 0%nat => (3 * w ^ 2 - K) * H + wp * D
  | 1%nat, 1%nat => w ^ 2
  | 2%nat, 2%nat => (3 * w ^ 2 - K) * H ^ 2 + 2 * H * D * wp + w ^ 2 * D ^ 2
  | 3%nat, 3%nat => K - w ^ 2
  | _, _ => 0
  end.

Theorem inverse_at (H D : R -> R) (x : nat -> R) (i j : nat) :
  D (x 1%nat) <> 0 -> (i < 4)%nat -> (j < 4)%nat ->
  sum4 (fun k => gR H D x i k * giR H D x k j) = if Nat.eqb i j then 1 else 0.
Proof.
  intros HD Hi Hj. unfold sum4, gR, giR.
  destruct i as [| [| [| [| i]]]]; [| | | | lia];
    destruct j as [| [| [| [| j]]]]; try lia; cbn [Nat.eqb]; field; exact HD.
Qed.

Theorem frame_orthonormal (H D : R -> R) (x : nat -> R) (k l : nat) :
  0 < D (x 1%nat) -> (k < 4)%nat -> (l < 4)%nat ->
  bil (gR H D x) (efr H D x k) (efr H D x l) = if Nat.eqb k l then (if Nat.eqb k 0 then -1 else 1) else 0.
Proof.
  intros HD Hk Hl. unfold bil, sum4, gR, efr.
  destruct k as [| [| [| [| k]]]]; [| | | | lia];
    destruct l as [| [| [| [| l]]]]; try lia; cbn [Nat.eqb]; field; lra.
Qed.

Lemma metric_ph (H D : R -> R) (x : nat -> R) (i j : nat) (t : R) :
  gR H D (upd x 2 t) i j = gR H D x i j.
Proof. unfold gR, upd. cbn [Nat.eqb]. reflexivity. Qed.

Theorem circle_timelike (H D : R -> R) (x : nat -> R) :
  D (x 1%nat) ^ 2 < H (x 1%nat) ^ 2 -> gR H D x 2 2 < 0.
Proof. intros Hlt. unfold gR. lra. Qed.

Theorem slices_spacelike (H D : R -> R) (x v : nat -> R) :
  H (x 1%nat) ^ 2 < D (x 1%nat) ^ 2 -> v 0%nat = 0 ->
  (v 1%nat <> 0 \/ v 2%nat <> 0 \/ v 3%nat <> 0) ->
  0 < bil (gR H D x) v v.
Proof.
  intros Hlt Hv0 Hv. unfold bil, sum4, gR. rewrite Hv0.
  destruct Hv as [H1 | [H2 | H3]];
    [pose proof (Rsqr_pos_lt _ H1) | pose proof (Rsqr_pos_lt _ H2) | pose proof (Rsqr_pos_lt _ H3)];
    unfold Rsqr in *; nra.
Qed.

Theorem no_closed_causal (H D : R -> R) (c dc : R -> nat -> R) :
  (forall s, 0 <= s <= 1 -> H (c s 1%nat) ^ 2 < D (c s 1%nat) ^ 2) ->
  (forall s, 0 <= s <= 1 -> is_derive (fun u => c u 0%nat) s (dc s 0%nat)) ->
  (forall s, 0 <= s <= 1 -> bil (gR H D (c s)) (dc s) (dc s) <= 0) ->
  (forall s, 0 <= s <= 1 -> dc s 0%nat <> 0 \/ dc s 1%nat <> 0 \/ dc s 2%nat <> 0 \/ dc s 3%nat <> 0) ->
  c 1 0%nat <> c 0 0%nat.
Proof.
  intros Hlt Hcd Hcaus Hnz E.
  assert (Hd : forall s, Rmin 0 1 <= s <= Rmax 0 1 -> is_derive (fun u => c u 0%nat) s (dc s 0%nat))
    by (intros s Hs; rewrite Rmin_left, Rmax_right in Hs by lra; exact (Hcd s Hs)).
  destruct (mvt_on (fun u => c u 0%nat) (fun s => dc s 0%nat) 0 1 Hd) as [s [Hs Hmvt]].
  rewrite Rmin_left, Rmax_right in Hs by lra. rewrite E in Hmvt.
  assert (H0 : dc s 0%nat = 0) by lra.
  destruct (Hnz s Hs) as [Hz0 | Hv]; [contradiction |].
  pose proof (slices_spacelike H D (c s) (dc s) (Hlt s Hs) H0 Hv). pose proof (Hcaus s Hs). lra.
Qed.

Section JetTransfer.
Variables (H H1 H2 D D1 D2 : R -> R) (DomR : R -> Prop).
Hypotheses (Hopen : forall r, DomR r -> locally r DomR)
           (HD : forall r, DomR r -> 0 < D r)
           (Hder : forall r, DomR r -> is_derive H r (H1 r) /\ is_derive H1 r (H2 r) /\
                                       is_derive D r (D1 r) /\ is_derive D1 r (D2 r)).

Let FA : list ((nat -> R) -> R) := ((fun y : nat -> R => D (y 1%nat)) :: nil)%list.
Let FO : list ((nat -> R) -> R) :=
  ((fun y : nat -> R => H (y 1%nat)) :: (fun y : nat -> R => H1 (y 1%nat)) :: (fun y : nat -> R => H2 (y 1%nat))
   :: (fun y : nat -> R => D1 (y 1%nat)) :: (fun y : nat -> R => D2 (y 1%nat)) :: nil)%list.
Let mA : list bool := (true :: nil)%list.
Let mO : list bool := (true :: true :: false :: true :: false :: nil)%list.
Let Dom (y : nat -> R) : Prop := DomR (y 1%nat).

Lemma rules_ok : rules_hold FA FO mA mO rules_t Dom.
Proof.
  split; [| split; [| split]].
  - intros y m Hy. destruct m as [| [| m]]; unfold Dom, upd; cbn [Nat.eqb];
      [apply filter_forall; intros; exact Hy | exact (Hopen _ Hy) | apply filter_forall; intros; exact Hy].
  - intros y Hy. cbn [nacelle.at_point map FA]. pose proof (HD _ Hy). repeat constructor; lra.
  - intros y m i Hy Hi _. cbn [length FA] in Hi. destruct i as [| i]; [| lia].
    destruct (Hder _ Hy) as (_ & _ & HD1 & _).
    assert (HAy : List.Forall (fun v => v <> 0) (nacelle.at_point FA y))
      by (cbn [nacelle.at_point map FA]; pose proof (HD _ Hy); repeat constructor; lra).
    destruct m as [| [| m]]; cbn [nth FA rules_t fst snd upd Nat.eqb].
    + cbn [lev]. eapply is_derive_eq; [| apply is_derive_const]; reflexivity.
    + apply (is_derive_eq _ _ (D1 (y 1%nat))); [| exact HD1].
      erewrite lev_lp_of; [| exact HAy | reflexivity]. cbn [nacelle.at_point map FO rx_eval nth]. reflexivity.
    + cbn [lev]. eapply is_derive_eq; [| apply is_derive_const]; reflexivity.
  - intros y m j Hy Hj Hm. cbn [length FO] in Hj.
    destruct (Hder _ Hy) as (HH1 & HH2 & _ & HD2).
    assert (HAy : List.Forall (fun v => v <> 0) (nacelle.at_point FA y))
      by (cbn [nacelle.at_point map FA]; pose proof (HD _ Hy); repeat constructor; lra).
    destruct j as [| [| [| [| [| j]]]]]; [| | cbn [nth mO] in Hm; discriminate | | cbn [nth mO] in Hm; discriminate | lia];
      destruct m as [| [| m]]; cbn [nth FO rules_t fst snd upd Nat.eqb];
      try solve [cbn [lev]; eapply is_derive_eq; [| apply is_derive_const]; reflexivity].
    + apply (is_derive_eq _ _ (H1 (y 1%nat))); [| exact HH1].
      erewrite lev_lp_of; [| exact HAy | reflexivity]. cbn [nacelle.at_point map FO rx_eval nth]. reflexivity.
    + apply (is_derive_eq _ _ (H2 (y 1%nat))); [| exact HH2].
      erewrite lev_lp_of; [| exact HAy | reflexivity]. cbn [nacelle.at_point map FO rx_eval nth]. reflexivity.
    + apply (is_derive_eq _ _ (D2 (y 1%nat))); [| exact HD2].
      erewrite lev_lp_of; [| exact HAy | reflexivity]. cbn [nacelle.at_point map FO rx_eval nth]. reflexivity.
Qed.

Lemma g_eq y i j : (i < 4)%nat -> (j < 4)%nat ->
  gR H D y i j = lev (nacelle.at_point FA y) (nacelle.at_point FO y) (g_lp i j).
Proof.
  intros Hi Hj. destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia;
    match goal with |- _ = lev _ _ ?e => set (p := e); vm_compute in (value of p); subst p end;
    unfold gR, FA, FO; cbn [nacelle.at_point map]; lev_lit; field.
Qed.

Lemma along_eq x va vb vaR vbR : DomR (x 1%nat) ->
  (forall i, (i < 4)%nat -> vaR i = lev (nacelle.at_point FA x) (nacelle.at_point FO x) (va i)) ->
  (forall j, (j < 4)%nat -> vbR j = lev (nacelle.at_point FA x) (nacelle.at_point FO x) (vb j)) ->
  along (gR H D x) (giR H D x)
    (fun a b m => Derive (fun t => gR H D (upd x m t) a b) (x m))
    (fun a b m n => Derive (fun t => Derive (fun t1 => gR H D (upd (upd x n t) m t1) a b) (upd x n t m)) (x n))
    vaR vbR
  = einstein_at g_lp gi_lp FA FO x va vb.
Proof.
  intros Hx Hva Hvb. pose proof (HD _ Hx) as HDr.
  assert (HA : List.Forall (fun v => v <> 0) (nacelle.at_point FA x))
    by (cbn [nacelle.at_point map FA]; repeat constructor; lra).
  unfold einstein_at. apply along_ext.
  - intros i j Hi Hj. apply g_eq; assumption.
  - intros i j Hi Hj. destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia;
      unfold gi_lp; try (erewrite lev_lp_of; [| exact HA | reflexivity]);
      unfold giR, FA, FO; cbn [lev rx_eval nth nacelle.at_point map]; field; lra.
  - intros i j m Hi Hj _. f_equal. apply functional_extensionality; intros t. apply g_eq; assumption.
  - intros i j m n Hi Hj _ _. f_equal. apply functional_extensionality; intros t.
    f_equal. apply functional_extensionality; intros t1. apply g_eq; assumption.
  - exact Hva.
  - exact Hvb.
Qed.

Theorem einstein_partials x i j : DomR (x 1%nat) -> (i < 4)%nat -> (j < 4)%nat ->
  GR H D x i j =
  Cval (H (x 1%nat)) (D (x 1%nat))
    (H1 (x 1%nat) / (2 * D (x 1%nat)))
    ((H2 (x 1%nat) * D (x 1%nat) - H1 (x 1%nat) * D1 (x 1%nat)) / (2 * D (x 1%nat) ^ 2))
    (D2 (x 1%nat) / D (x 1%nat)) i j.
Proof.
  intros Hx Hi Hj. destruct curv_ok as [Hchk Hok]. pose proof (HD _ Hx) as HDr.
  assert (HA : List.Forall (fun v => v <> 0) (nacelle.at_point FA x))
    by (cbn [nacelle.at_point map FA]; repeat constructor; lra).
  unfold GR.
  rewrite (Ein_along_cb (nacelle.at_point FA x) (nacelle.at_point FO x) _ _ _ _ i j Hi Hj).
  rewrite (along_eq x (cb i) (cb j) _ _ Hx (fun _ _ => eq_refl) (fun _ _ => eq_refl)).
  rewrite (einstein_at_formal FA FO mA mO rules_t Dom g_lp gi_lp (cb i) (cb j) x rules_ok Hx Hok).
  assert (Hin : In (cb i, cb j, lp_of (Gx i j)) frames_t)
    by (unfold frames_t; apply in_or_app; right; apply in_frame_grid; assumption).
  rewrite (proj2 (curv_check_correct lp_eqb (lev (nacelle.at_point FA x) (nacelle.at_point FO x)) _ _
                    g_lp gi_lp rules_t frames_t HA (lp_zero_eq _ _) Hchk) _ _ _ Hin).
  destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia;
    (erewrite lev_lp_of; [| exact HA | reflexivity]);
    unfold Cval, Gx, rhox, Omx, Om1x, kapx, FA, FO; cbn [rx_eval nth nacelle.at_point map]; field; lra.
Qed.

Theorem frame_einstein x k l : DomR (x 1%nat) -> (k < 4)%nat -> (l < 4)%nat ->
  frameG H D x k l =
  Tval (H1 (x 1%nat) / (2 * D (x 1%nat)))
    ((H2 (x 1%nat) * D (x 1%nat) - H1 (x 1%nat) * D1 (x 1%nat)) / (2 * D (x 1%nat) ^ 2))
    (D2 (x 1%nat) / D (x 1%nat)) k l.
Proof.
  intros Hx Hk Hl. destruct curv_ok as [Hchk Hok]. pose proof (HD _ Hx) as HDr.
  assert (HA : List.Forall (fun v => v <> 0) (nacelle.at_point FA x))
    by (cbn [nacelle.at_point map FA]; repeat constructor; lra).
  assert (Hflp : forall q, (q < 4)%nat -> forall i, (i < 4)%nat ->
    efr H D x q i = lev (nacelle.at_point FA x) (nacelle.at_point FO x) (flp q i)).
  { intros q Hq i Hi. destruct q as [| [| [| [| q]]]]; [| | | | lia]; destruct i as [| [| [| [| i]]]]; try lia;
      unfold flp; try (erewrite lev_lp_of; [| exact HA | reflexivity]);
      unfold efr, FA, FO; cbn [lev rx_eval nth nacelle.at_point map]; field; lra. }
  unfold frameG, GR. rewrite <- along_bil.
  rewrite (along_eq x (flp k) (flp l) _ _ Hx (Hflp k Hk) (Hflp l Hl)).
  rewrite (einstein_at_formal FA FO mA mO rules_t Dom g_lp gi_lp (flp k) (flp l) x rules_ok Hx Hok).
  assert (Hin : In (flp k, flp l, lp_of (Tx k l)) frames_t)
    by (unfold frames_t; apply in_or_app; left; apply in_frame_grid; assumption).
  rewrite (proj2 (curv_check_correct lp_eqb (lev (nacelle.at_point FA x) (nacelle.at_point FO x)) _ _
                    g_lp gi_lp rules_t frames_t HA (lp_zero_eq _ _) Hchk) _ _ _ Hin).
  destruct k as [| [| [| [| k]]]]; [| | | | lia]; destruct l as [| [| [| [| l]]]]; try lia;
    (erewrite lev_lp_of; [| exact HA | reflexivity]);
    unfold Tval, Tx, rhox, Omx, Om1x, kapx, FA, FO; cbn [rx_eval nth nacelle.at_point map]; field; lra.
Qed.

End JetTransfer.

(* pointwise null energy condition for Tval w wp K *)
Lemma nec_iff (w wp K : R) :
  nec4 (Tval w wp K) <->
  ((0 <= K -> 2 * Rabs wp <= 4 * w ^ 2 - K) /\ (K < 0 -> wp ^ 2 <= 2 * w ^ 2 * (2 * w ^ 2 - K))).
Proof.
  assert (HTQ : forall k, eta4 k = 0 ->
    TQ (Tval w wp K) k =
    2 * w ^ 2 * (k 0%nat * k 0%nat) + (2 * w ^ 2 - K) * (k 1%nat * k 1%nat + k 2%nat * k 2%nat)
    + 2 * wp * k 0%nat * k 2%nat).
  { intros k Hk.
    assert (E : TQ (Tval w wp K) k - (2 * w ^ 2 * (k 0%nat * k 0%nat)
                + (2 * w ^ 2 - K) * (k 1%nat * k 1%nat + k 2%nat * k 2%nat) + 2 * wp * k 0%nat * k 2%nat)
                = (K - w ^ 2) * eta4 k) by (unfold TQ, sum4, Tval, eta4; ring).
    rewrite Hk in E. lra. }
  split.
  - intros Hnec.
    assert (Hep : eta4 (v4 1 0 1 0) = 0) by (unfold eta4, v4; ring).
    pose proof (Hnec (v4 1 0 1 0) Hep) as Hp. rewrite (HTQ _ Hep) in Hp; cbn [v4] in Hp.
    assert (Hem : eta4 (v4 1 0 (-1) 0) = 0) by (unfold eta4, v4; ring).
    pose proof (Hnec (v4 1 0 (-1) 0) Hem) as Hm. rewrite (HTQ _ Hem) in Hm; cbn [v4] in Hm.
    split.
    + intros _. unfold Rabs. destruct (Rcase_abs wp); lra.
    + intros HK. set (A := 2 * w ^ 2 - K). assert (HA : 0 < A) by (unfold A; nra).
      assert (HwA : - A < wp /\ wp < A) by (unfold A; lra).
      set (s := - wp / A).
      assert (Hss : 0 < 1 - s * s).
      { replace (1 - s * s) with ((A * A - wp * wp) / (A * A)) by (unfold s; field; lra).
        apply Rdiv_lt_0_compat; nra. }
      set (q := sqrt (1 - s * s)).
      assert (Hq : q * q = 1 - s * s) by (unfold q; apply sqrt_sqrt; lra).
      assert (Hes : eta4 (v4 1 0 s q) = 0) by (unfold eta4, v4; nra).
      pose proof (Hnec (v4 1 0 s q) Hes) as Hs. rewrite (HTQ _ Hes) in Hs; cbn [v4] in Hs.
      replace (2 * w ^ 2 * (1 * 1) + (2 * w ^ 2 - K) * (0 * 0 + s * s) + 2 * wp * 1 * s)
        with ((2 * w ^ 2 * A - wp ^ 2) / A) in Hs by (unfold s, A; field; lra).
      assert (Hinv : 0 < / A) by (apply Rinv_0_lt_compat, HA).
      unfold Rdiv in Hs.
      assert (Hnum : 0 <= 2 * w ^ 2 * A - wp ^ 2)
        by (apply Rmult_le_reg_r with (/ A); [exact Hinv | rewrite Rmult_0_l; exact Hs]).
      unfold A in Hnum. nra.
  - intros [Hpos Hneg] k Hk. rewrite (HTQ k Hk). destruct (Rle_or_lt 0 K) as [HK | HK].
    + specialize (Hpos HK).
      assert (Ha0 : Rabs (k 0%nat) * Rabs (k 0%nat) = k 0%nat * k 0%nat)
        by (unfold Rabs; destruct (Rcase_abs (k 0%nat)); ring).
      assert (Ha2 : Rabs (k 2%nat) * Rabs (k 2%nat) = k 2%nat * k 2%nat)
        by (unfold Rabs; destruct (Rcase_abs (k 2%nat)); ring).
      assert (Hcr : - (2 * Rabs wp * (Rabs (k 0%nat) * Rabs (k 2%nat))) <= 2 * wp * k 0%nat * k 2%nat).
      { replace (2 * Rabs wp * (Rabs (k 0%nat) * Rabs (k 2%nat)))
          with (2 * Rabs (wp * k 0%nat * k 2%nat)) by (repeat rewrite Rabs_mult; ring).
        pose proof (RRle_abs (- (wp * k 0%nat * k 2%nat))) as Hle. rewrite Rabs_Ropp in Hle. lra. }
      pose proof (Rabs_pos wp) as HRw. pose proof (Rabs_pos (k 0%nat)) as HR0. pose proof (Rabs_pos (k 2%nat)) as HR2.
      set (a0 := Rabs (k 0%nat)) in *. set (a2 := Rabs (k 2%nat)) in *.
      rewrite <- Ha0, <- Ha2. unfold eta4 in Hk.
      assert (H12 : k 1%nat * k 1%nat + a2 * a2 <= a0 * a0) by nra.
      assert (Ha20 : a2 <= a0) by nra.
      assert (Hmul : 2 * Rabs wp * (a0 * a2) <= (4 * w ^ 2 - K) * (a0 * a2))
        by (apply Rmult_le_compat_r; [nra | exact Hpos]).
      destruct (Rle_or_lt 0 (2 * w ^ 2 - K)) as [HA | HA].
      * assert (Id : 2 * w ^ 2 * (a0 * a0) + (2 * w ^ 2 - K) * (a2 * a2) - (4 * w ^ 2 - K) * (a0 * a2)
                     = 2 * w ^ 2 * (a0 - a2) ^ 2 + K * a2 * (a0 - a2)) by ring.
        assert (0 <= 2 * w ^ 2 * (a0 - a2) ^ 2) by (apply Rmult_le_pos; nra).
        assert (0 <= K * a2 * (a0 - a2)) by (apply Rmult_le_pos; [apply Rmult_le_pos; lra | lra]).
        assert (0 <= (2 * w ^ 2 - K) * (k 1%nat * k 1%nat)) by (apply Rmult_le_pos; [exact HA | nra]).
        rewrite Rmult_plus_distr_l. lra.
      * assert (Htop : (2 * w ^ 2 - K) * (a0 * a0) <= (2 * w ^ 2 - K) * (k 1%nat * k 1%nat + a2 * a2))
          by (apply Rmult_le_compat_neg_l; [lra | exact H12]).
        assert (H4 : 0 <= 4 * w ^ 2 - K) by lra.
        assert (Haa : (4 * w ^ 2 - K) * (a0 * a2) <= (4 * w ^ 2 - K) * (a0 * a0))
          by (apply Rmult_le_compat_l; [exact H4 | nra]).
        nra.
    + specialize (Hneg HK). set (A := 2 * w ^ 2 - K). assert (HA : 0 < A) by (unfold A; nra).
      assert (Id : A * (2 * w ^ 2 * (k 0%nat * k 0%nat) + A * (k 1%nat * k 1%nat + k 2%nat * k 2%nat)
                        + 2 * wp * k 0%nat * k 2%nat)
                   = (A * k 2%nat + wp * k 0%nat) ^ 2 + (2 * w ^ 2 * A - wp ^ 2) * (k 0%nat * k 0%nat)
                     + A * A * (k 1%nat * k 1%nat)) by ring.
      assert (0 <= (A * k 2%nat + wp * k 0%nat) ^ 2) by apply pow2_ge_0.
      assert (0 <= (2 * w ^ 2 * A - wp ^ 2) * (k 0%nat * k 0%nat))
        by (apply Rmult_le_pos; [unfold A; nra | nra]).
      assert (0 <= A * A * (k 1%nat * k 1%nat)) by (apply Rmult_le_pos; nra).
      apply Rmult_le_reg_l with A; [exact HA | rewrite Rmult_0_r; lra].
Qed.

(* bidirectional Gronwall uniqueness for |Om * Om'| <= L * Om^2 *)
Lemma gronwall_zero (Om Om1 : R -> R) (u v L r0 : R) :
  0 <= L -> u <= r0 <= v -> Om r0 = 0 ->
  (forall t, u <= t <= v -> is_derive Om t (Om1 t)) ->
  (forall t, u <= t <= v -> - L * Om t ^ 2 <= Om t * Om1 t /\ Om t * Om1 t <= L * Om t ^ 2) ->
  forall r, u <= r <= v -> Om r = 0.
Proof.
  intros HL Hr0 H0 Hder Hbd r Hr.
  set (c := if Rle_dec r0 r then - (2 * L) else 2 * L).
  set (F := fun t => exp (c * t) * (Om t * Om t)).
  set (dF := fun t => exp (c * t) * (2 * Om t * Om1 t + c * (Om t * Om t))).
  assert (HDF : forall s, Rmin r0 r <= s <= Rmax r0 r -> is_derive F s (dF s)).
  { intros s Hs.
    assert (Hsuv : u <= s <= v) by (unfold Rmin, Rmax in Hs; destruct (Rle_dec r0 r); lra).
    assert (H1 : derivable_pt_lim (fun z => exp (c * z)) s (c * exp (c * s)))
      by (apply is_derive_Reals; auto_derive; [repeat split | ring]).
    assert (H2 : derivable_pt_lim Om s (Om1 s)) by (apply is_derive_Reals, Hder, Hsuv).
    unfold F, dF. apply is_derive_Reals.
    replace (exp (c * s) * (2 * Om s * Om1 s + c * (Om s * Om s)))
      with ((c * exp (c * s)) * (Om s * Om s) + exp (c * s) * (Om1 s * Om s + Om s * Om1 s)) by ring.
    exact (derivable_pt_lim_mult _ _ s _ _ H1 (derivable_pt_lim_mult Om Om s _ _ H2 H2)). }
  destruct (mvt_on F dF r0 r HDF) as [s [Hs Hmvt]].
  assert (Hsuv : u <= s <= v) by (unfold Rmin, Rmax in Hs; destruct (Rle_dec r0 r); lra).
  unfold F, dF in Hmvt. rewrite H0 in Hmvt.
  destruct (Hbd s Hsuv) as [Hlo Hhi].
  pose proof (exp_pos (c * s)) as Hes. pose proof (exp_pos (c * r)) as Her.
  assert (Hprod : (2 * Om s * Om1 s + c * (Om s * Om s)) * (r - r0) <= 0)
    by (unfold c; destruct (Rle_dec r0 r); nra).
  assert (Hrhs : exp (c * s) * (2 * Om s * Om1 s + c * (Om s * Om s)) * (r - r0) <= 0).
  { replace (exp (c * s) * (2 * Om s * Om1 s + c * (Om s * Om s)) * (r - r0))
      with (exp (c * s) * ((2 * Om s * Om1 s + c * (Om s * Om s)) * (r - r0))) by ring.
    rewrite <- (Rmult_0_r (exp (c * s))). apply Rmult_le_compat_l; lra. }
  rewrite !Rmult_0_r, Rminus_0_r in Hmvt.
  assert (HOm2 : Om r * Om r <= 0)
    by (apply Rmult_le_reg_l with (exp (c * r)); [exact Her | rewrite Rmult_0_r, Hmvt; exact Hrhs]).
  nra.
Qed.

Theorem nec_vorticity_zero (H H1 H2 D D1 D2 : R -> R) (a b r0 : R) :
  (forall r, a < r < b -> 0 < D r) ->
  (forall r, a < r < b ->
    is_derive H r (H1 r) /\ is_derive H1 r (H2 r) /\
    is_derive D r (D1 r) /\ is_derive D1 r (D2 r)) ->
  (forall r, a < r < b -> continuity_pt D2 r) ->
  (forall x, a < x 1%nat < b -> nec4 (frameG H D x)) ->
  a < r0 < b -> H1 r0 = 0 ->
  forall r, a < r < b -> H1 r = 0 /\ H r = H r0 /\ D2 r <= 0.
Proof.
  intros HD Hder HcD2 Hnec Hr0 HH10.
  set (Om := fun t => H1 t / (2 * D t)).
  set (Om1 := fun t => (H2 t * D t - H1 t * D1 t) / (2 * D t ^ 2)).
  set (K := fun t => D2 t / D t).
  assert (Hopen : forall t, a < t < b -> locally t (fun z => a < z < b))
    by (intros t [Ha Hb]; apply filter_and; [apply open_gt, Ha | apply open_lt, Hb]).
  assert (Hnec_pt : forall t, a < t < b -> nec4 (Tval (Om t) (Om1 t) (K t))).
  { intros t Ht.
    pose (xt := fun i : nat => if Nat.eqb i 1 then t else 0).
    assert (Hxt : a < xt 1%nat < b) by (unfold xt; cbn [Nat.eqb]; exact Ht).
    assert (Heq : forall k l, (k < 4)%nat -> (l < 4)%nat -> frameG H D xt k l = Tval (Om t) (Om1 t) (K t) k l)
      by (intros k l Hk Hl; exact (frame_einstein H H1 H2 D D1 D2 _ Hopen HD Hder xt k l Hxt Hk Hl)).
    exact (proj1 (nec4_ext _ _ Heq) (Hnec xt Hxt)). }
  assert (HOm_der : forall t, a < t < b -> is_derive Om t (Om1 t)).
  { intros t Ht. destruct (Hder t Ht) as (_ & HH2 & HD1 & _). pose proof (HD t Ht) as HDt.
    apply is_derive_Reals. unfold Om, Om1.
    replace ((H2 t * D t - H1 t * D1 t) / (2 * D t ^ 2))
      with ((H2 t * (2 * D t) - (2 * D1 t) * H1 t) / Rsqr (2 * D t)) by (unfold Rsqr; field; lra).
    exact (derivable_pt_lim_div H1 (fun z => 2 * D z) t (H2 t) (2 * D1 t)
             (proj1 (is_derive_Reals H1 t (H2 t)) HH2)
             (derivable_pt_lim_scal D 2 t (D1 t) (proj1 (is_derive_Reals D t (D1 t)) HD1)) ltac:(lra)). }
  assert (HOm_zero : forall r, a < r < b -> Om r = 0).
  { intros r Hr.
    set (u := Rmin r0 r). set (v := Rmax r0 r).
    assert (Huv : u <= v) by (unfold u, v; apply Rle_trans with r0; [apply Rmin_l | apply Rmax_l]).
    assert (Hub : forall t, u <= t <= v -> a < t < b)
      by (intros t Ht; unfold u, v, Rmin, Rmax in Ht; destruct (Rle_dec r0 r); lra).
    assert (HcOm : forall t, u <= t <= v -> continuity_pt Om t)
      by (intros t Ht; apply derivable_continuous_pt; exists (Om1 t); apply is_derive_Reals, HOm_der, Hub, Ht).
    assert (HcOm2 : forall t, u <= t <= v -> continuity_pt (fun z => Om z * Om z) t)
      by (intros t Ht; exact (continuity_pt_mult Om Om t (HcOm t Ht) (HcOm t Ht))).
    assert (HcNK : forall t, u <= t <= v -> continuity_pt (fun z => - K z) t).
    { intros t Ht. pose proof (Hub t Ht) as Hab. destruct (Hder t Hab) as (_ & _ & HD1 & _).
      pose proof (HD t Hab) as HDt.
      assert (HcD : continuity_pt D t)
        by (apply derivable_continuous_pt; exists (D1 t); apply is_derive_Reals, HD1).
      exact (continuity_pt_opp K t (continuity_pt_div D2 D t (HcD2 t Hab) HcD ltac:(lra))). }
    destruct (continuity_ab_maj (fun z => Om z * Om z) u v Huv HcOm2) as [c1 [HM1 _]].
    destruct (continuity_ab_maj (fun z => - K z) u v Huv HcNK) as [c2 [HM2 _]].
    set (M1 := Om c1 * Om c1). set (M2 := Rmax 0 (- K c2)). set (L := 1 + 4 * M1 + 2 * M2).
    assert (HM10 : 0 <= M1) by (unfold M1; nra).
    assert (HM20 : 0 <= M2) by (unfold M2; apply Rmax_l).
    assert (HL1 : 1 <= L) by (unfold L; lra).
    assert (HLL : L <= L ^ 2) by nra.
    assert (Hbd : forall t, u <= t <= v -> - L * Om t ^ 2 <= Om t * Om1 t /\ Om t * Om1 t <= L * Om t ^ 2).
    { intros t Ht.
      pose proof (HM1 t Ht) as HOm_le. fold M1 in HOm_le.
      assert (HOm_sq : Om t ^ 2 <= M1) by (replace (Om t ^ 2) with (Om t * Om t) by ring; exact HOm_le).
      assert (HNK_M2 : - K t <= M2)
        by (unfold M2; apply Rle_trans with (- K c2); [exact (HM2 t Ht) | apply Rmax_r]).
      assert (HLdef : L = 1 + 4 * M1 + 2 * M2) by reflexivity.
      pose proof (proj1 (nec_iff (Om t) (Om1 t) (K t)) (Hnec_pt t (Hub t Ht))) as [Hpos Hneg].
      assert (Hsq : Om1 t ^ 2 <= L ^ 2 * Om t ^ 2).
      { set (w0 := Om t) in *; set (wp0 := Om1 t) in *; set (K0 := K t) in *; clearbody w0 wp0 K0 L M1 M2.
        destruct (Rle_or_lt 0 K0) as [HK | HK].
        - specialize (Hpos HK).
          assert (- (2 * w0 ^ 2) <= wp0 /\ wp0 <= 2 * w0 ^ 2)
            by (unfold Rabs in Hpos; destruct (Rcase_abs wp0); lra).
          assert (wp0 ^ 2 <= 4 * w0 ^ 2 * w0 ^ 2) by nra.
          assert (4 * w0 ^ 2 <= L ^ 2) by lra.
          assert (4 * w0 ^ 2 * w0 ^ 2 <= L ^ 2 * w0 ^ 2) by (apply Rmult_le_compat_r; [nra | assumption]).
          lra.
        - specialize (Hneg HK).
          assert (2 * (2 * w0 ^ 2 - K0) <= L ^ 2) by lra.
          assert (2 * w0 ^ 2 * (2 * w0 ^ 2 - K0) <= L ^ 2 * w0 ^ 2)
            by (replace (2 * w0 ^ 2 * (2 * w0 ^ 2 - K0)) with (2 * (2 * w0 ^ 2 - K0) * w0 ^ 2) by ring;
                apply Rmult_le_compat_r; [nra | assumption]).
          lra. }
      set (w0 := Om t) in *; set (wp0 := Om1 t) in *; clearbody w0 wp0 L.
      assert ((wp0 * w0) ^ 2 <= (L * w0 ^ 2) ^ 2)
        by (replace ((wp0 * w0) ^ 2) with (w0 ^ 2 * wp0 ^ 2) by ring;
            replace ((L * w0 ^ 2) ^ 2) with (w0 ^ 2 * (L ^ 2 * w0 ^ 2)) by ring;
            apply Rmult_le_compat_l; [nra | exact Hsq]).
      assert (0 <= L * w0 ^ 2) by (apply Rmult_le_pos; nra).
      nra. }
    apply (gronwall_zero Om Om1 u v L r0);
      [lra
      | unfold u, v; split; [apply Rmin_l | apply Rmax_l]
      | unfold Om; rewrite HH10; field; pose proof (HD r0 Hr0); lra
      | intros t Ht; apply HOm_der, Hub, Ht
      | exact Hbd
      | unfold u, v; split; [apply Rmin_r | apply Rmax_r]]. }
  assert (HH1_zero : forall r, a < r < b -> H1 r = 0).
  { intros r Hr. pose proof (HOm_zero r Hr) as HO. unfold Om in HO. pose proof (HD r Hr).
    apply Rmult_eq_reg_r with (/ (2 * D r)); [rewrite Rmult_0_l; exact HO | apply Rinv_neq_0_compat; lra]. }
  intros r Hr. split; [exact (HH1_zero r Hr) | split].
  - assert (HdH : forall s, Rmin r0 r <= s <= Rmax r0 r -> is_derive H s (H1 s))
      by (intros s Hs; unfold Rmin, Rmax in Hs; destruct (Rle_dec r0 r); exact (proj1 (Hder s ltac:(lra)))).
    destruct (mvt_on H H1 r0 r HdH) as [s [Hs Hmvt]].
    assert (Hsab : a < s < b) by (unfold Rmin, Rmax in Hs; destruct (Rle_dec r0 r); lra).
    rewrite (HH1_zero s Hsab) in Hmvt. lra.
  - pose proof (proj1 (nec_iff (Om r) (Om1 r) (K r)) (Hnec_pt r Hr)) as [Hpos _].
    rewrite (HOm_zero r Hr) in Hpos. pose proof (Rabs_pos (Om1 r)).
    assert (HKle : K r <= 0) by (destruct (Rle_or_lt 0 (K r)) as [HK | HK]; [specialize (Hpos HK); lra | lra]).
    unfold K in HKle. pose proof (HD r Hr).
    replace (D2 r) with (D r * (D2 r / D r)) by (field; lra). nra.
Qed.

Corollary nec_no_localized_rotation (H H1 H2 D D1 D2 : R -> R) (a b r0 r1 : R) :
  (forall r, a < r < b -> 0 < D r) ->
  (forall r, a < r < b ->
    is_derive H r (H1 r) /\ is_derive H1 r (H2 r) /\
    is_derive D r (D1 r) /\ is_derive D1 r (D2 r)) ->
  (forall r, a < r < b -> continuity_pt D2 r) ->
  a < r0 < b -> a < r1 < b -> H1 r0 = 0 -> H1 r1 <> 0 ->
  ~ (forall x, a < x 1%nat < b -> nec4 (frameG H D x)).
Proof.
  intros HD Hder HcD2 Hr0 Hr1 H0 H1nz Hnec.
  destruct (nec_vorticity_zero H H1 H2 D D1 D2 a b r0 HD Hder HcD2 Hnec Hr0 H0 r1 Hr1) as [H1z _].
  exact (H1nz H1z).
Qed.

Corollary nec_irrotational_no_closed_causal (H H1 H2 D D1 D2 : R -> R) (a b r0 : R) (c dc : R -> nat -> R) :
  (forall r, a < r < b -> 0 < D r) ->
  (forall r, a < r < b ->
    is_derive H r (H1 r) /\ is_derive H1 r (H2 r) /\
    is_derive D r (D1 r) /\ is_derive D1 r (D2 r)) ->
  (forall r, a < r < b -> continuity_pt D2 r) ->
  (forall x, a < x 1%nat < b -> nec4 (frameG H D x)) ->
  a < r0 < b -> H1 r0 = 0 ->
  (forall s, 0 <= s <= 1 -> a < c s 1%nat < b) ->
  (forall s, 0 <= s <= 1 -> H r0 ^ 2 < D (c s 1%nat) ^ 2) ->
  (forall s, 0 <= s <= 1 -> is_derive (fun u => c u 0%nat) s (dc s 0%nat)) ->
  (forall s, 0 <= s <= 1 -> bil (gR H D (c s)) (dc s) (dc s) <= 0) ->
  (forall s, 0 <= s <= 1 -> dc s 0%nat <> 0 \/ dc s 1%nat <> 0 \/ dc s 2%nat <> 0 \/ dc s 3%nat <> 0) ->
  c 1 0%nat <> c 0 0%nat.
Proof.
  intros HD Hder HcD2 Hnec Hr0 HH10 Hdom Hlt Hcd Hcaus Hnz.
  apply (no_closed_causal H D c dc); try assumption.
  intros s Hs.
  destruct (nec_vorticity_zero H H1 H2 D D1 D2 a b r0 HD Hder HcD2 Hnec Hr0 HH10 (c s 1%nat) (Hdom s Hs))
    as (_ & -> & _).
  exact (Hlt s Hs).
Qed.

Corollary nec_static_no_closed_causal (H H1 H2 D D1 D2 : R -> R) (a b r0 : R) (c dc : R -> nat -> R) :
  (forall r, a < r < b -> 0 < D r) ->
  (forall r, a < r < b ->
    is_derive H r (H1 r) /\ is_derive H1 r (H2 r) /\
    is_derive D r (D1 r) /\ is_derive D1 r (D2 r)) ->
  (forall r, a < r < b -> continuity_pt D2 r) ->
  (forall x, a < x 1%nat < b -> nec4 (frameG H D x)) ->
  a < r0 < b -> H r0 = 0 -> H1 r0 = 0 ->
  (forall s, 0 <= s <= 1 -> a < c s 1%nat < b) ->
  (forall s, 0 <= s <= 1 -> is_derive (fun u => c u 0%nat) s (dc s 0%nat)) ->
  (forall s, 0 <= s <= 1 -> bil (gR H D (c s)) (dc s) (dc s) <= 0) ->
  (forall s, 0 <= s <= 1 -> dc s 0%nat <> 0 \/ dc s 1%nat <> 0 \/ dc s 2%nat <> 0 \/ dc s 3%nat <> 0) ->
  c 1 0%nat <> c 0 0%nat.
Proof.
  intros HD Hder HcD2 Hnec Hr0 HH0 HH10 Hdom Hcd Hcaus Hnz.
  apply (nec_irrotational_no_closed_causal H H1 H2 D D1 D2 a b r0 c dc HD Hder HcD2 Hnec Hr0 HH10 Hdom);
    try assumption.
  intros s Hs. rewrite HH0. pose proof (HD (c s 1%nat) (Hdom s Hs)). nra.
Qed.

End InhomogeneousGodel.

(* 7. The homogeneous Goedel-type universes of Reboucas and Tiomno,
   ds^2 = - (dt + H dph)^2 + dr^2 + D^2 dph^2 + dz^2, H = 2 w (cosh (m r) - 1) / m^2, D = sinh (m r) / m,
   for m > 0 and any w, Goedel's own at m^2 = 2 w^2, instantiated from InhomogeneousGodel with Om = w, Om' = 0, K = m^2. *)
Module GodelType.

#[local] Arguments exp : simpl never.

Definition Hfn (m w r : R) : R := 2 * w * (cosh (m * r) - 1) / m ^ 2.
Definition H1fn (m w r : R) : R := 2 * w * sinh (m * r) / m.
Definition H2fn (m w r : R) : R := 2 * w * cosh (m * r).
Definition Dfn (m r : R) : R := sinh (m * r) / m.
Definition D1fn (m r : R) : R := cosh (m * r).
Definition D2fn (m r : R) : R := m * sinh (m * r).

Definition Dom (m : R) (x : nat -> R) : Prop := 0 < m /\ 0 < x 1%nat.

Definition gR (m w : R) (x : nat -> R) (i j : nat) : R := InhomogeneousGodel.gR (Hfn m w) (Dfn m) x i j.
Definition giR (m w : R) (x : nat -> R) (i j : nat) : R := InhomogeneousGodel.giR (Hfn m w) (Dfn m) x i j.
Definition GR (m w : R) (x : nat -> R) (i j : nat) : R := InhomogeneousGodel.GR (Hfn m w) (Dfn m) x i j.
Definition efr (m w : R) (x : nat -> R) (k : nat) : nat -> R := InhomogeneousGodel.efr (Hfn m w) (Dfn m) x k.
Definition frameG (m w : R) (x : nat -> R) (k l : nat) : R := InhomogeneousGodel.frameG (Hfn m w) (Dfn m) x k l.

Lemma sinh_pos u : 0 < u -> 0 < sinh u.
Proof.
  intros Hu. unfold sinh. rewrite exp_Ropp.
  pose proof (exp_gt_1 u Hu). pose proof (exp_pos u).
  replace ((exp u - / exp u) / 2) with ((exp u ^ 2 - 1) / (2 * exp u)) by (field; lra).
  apply Rdiv_lt_0_compat; nra.
Qed.

Lemma Dfn_pos m r : 0 < m -> 0 < r -> 0 < Dfn m r.
Proof.
  intros Hm Hr. unfold Dfn. apply Rdiv_lt_0_compat; [apply sinh_pos; nra | exact Hm].
Qed.

Lemma profiles_derive m w r : 0 < m ->
  is_derive (Hfn m w) r (H1fn m w r) /\ is_derive (H1fn m w) r (H2fn m w r) /\
  is_derive (Dfn m) r (D1fn m r) /\ is_derive (D1fn m) r (D2fn m r).
Proof.
  intros Hm. unfold Hfn, H1fn, H2fn, Dfn, D1fn, D2fn, sinh, cosh.
  split; [| split; [| split]]; (auto_derive; [repeat split; try lra; try (apply pow_nonzero; lra) | field; lra]).
Qed.

Theorem inverse_at m w x i j : Dom m x -> (i < 4)%nat -> (j < 4)%nat ->
  sum4 (fun k => gR m w x i k * giR m w x k j) = if Nat.eqb i j then 1 else 0.
Proof.
  intros [Hm Hr] Hi Hj. apply InhomogeneousGodel.inverse_at; [pose proof (Dfn_pos m (x 1%nat) Hm Hr); lra | exact Hi | exact Hj].
Qed.

Theorem frame_orthonormal m w x k l : Dom m x -> (k < 4)%nat -> (l < 4)%nat ->
  bil (gR m w x) (efr m w x k) (efr m w x l) = if Nat.eqb k l then (if Nat.eqb k 0 then -1 else 1) else 0.
Proof.
  intros [Hm Hr] Hk Hl. apply InhomogeneousGodel.frame_orthonormal; [exact (Dfn_pos m (x 1%nat) Hm Hr) | exact Hk | exact Hl].
Qed.

(* coordinate Einstein tensor: G_tt = 3 w^2 - m^2, G_tph = (3 w^2 - m^2) H, G_rr = w^2,
   G_phph = w^2 D^2 + (3 w^2 - m^2) H^2 and G_zz = m^2 - w^2 *)
Theorem einstein_partials m w x i j : Dom m x -> (i < 4)%nat -> (j < 4)%nat ->
  GR m w x i j = InhomogeneousGodel.Cval (Hfn m w (x 1%nat)) (Dfn m (x 1%nat)) w 0 (m ^ 2) i j.
Proof.
  intros [Hm Hr] Hi Hj. unfold GR.
  rewrite (InhomogeneousGodel.einstein_partials (Hfn m w) (H1fn m w) (H2fn m w) (Dfn m) (D1fn m) (D2fn m)
             (fun r => 0 < r) (open_gt 0) (fun r H => Dfn_pos m r Hm H) (fun r _ => profiles_derive m w r Hm) x i j Hr Hi Hj).
  pose proof (sinh_pos (m * x 1%nat) ltac:(nra)).
  f_equal.
  - unfold H1fn, Dfn; field; split; lra.
  - unfold H2fn, Dfn, H1fn, D1fn; field; split; lra.
  - unfold D2fn, Dfn; field; split; lra.
Qed.

(* on the orthonormal frame G = diag (3 w^2 - m^2, w^2, w^2, m^2 - w^2) *)
Theorem frame_einstein m w x k l : Dom m x -> (k < 4)%nat -> (l < 4)%nat ->
  frameG m w x k l = diag4 (3 * w ^ 2 - m ^ 2) (w ^ 2) (w ^ 2) (m ^ 2 - w ^ 2) k l.
Proof.
  intros [Hm Hr] Hk Hl. unfold frameG.
  rewrite (InhomogeneousGodel.frame_einstein (Hfn m w) (H1fn m w) (H2fn m w) (Dfn m) (D1fn m) (D2fn m)
             (fun r => 0 < r) (open_gt 0) (fun r H => Dfn_pos m r Hm H) (fun r _ => profiles_derive m w r Hm) x k l Hr Hk Hl).
  pose proof (sinh_pos (m * x 1%nat) ltac:(nra)).
  replace (H1fn m w (x 1%nat) / (2 * Dfn m (x 1%nat))) with w by (unfold H1fn, Dfn; field; split; lra).
  replace ((H2fn m w (x 1%nat) * Dfn m (x 1%nat) - H1fn m w (x 1%nat) * D1fn m (x 1%nat)) / (2 * Dfn m (x 1%nat) ^ 2))
    with 0 by (unfold H2fn, Dfn, H1fn, D1fn; field; split; lra).
  replace (D2fn m (x 1%nat) / Dfn m (x 1%nat)) with (m ^ 2) by (unfold D2fn, Dfn; field; split; lra).
  destruct k as [| [| [| [| k]]]]; [| | | | lia]; destruct l as [| [| [| [| l]]]]; try lia;
    unfold InhomogeneousGodel.Tval, diag4; cbn [Nat.eqb]; reflexivity.
Qed.

(* exact parameter ranges for all four energy conditions *)
Theorem rt_nec m w x : Dom m x -> (nec4 (frameG m w x) <-> m ^ 2 <= 4 * w ^ 2).
Proof.
  intros Hx. eapply iff_trans; [apply (nec4_ext _ _ (fun k l => frame_einstein m w x k l Hx)) |].
  eapply iff_trans; [apply nec4_diag | split; [intros (H1 & H2 & H3); lra | intros H; repeat split; nra]].
Qed.

Theorem rt_sec m w x : Dom m x -> (sec4 (frameG m w x) <-> m ^ 2 <= 4 * w ^ 2).
Proof.
  intros Hx. eapply iff_trans; [apply (sec4_ext _ _ (fun k l => frame_einstein m w x k l Hx)) |].
  eapply iff_trans; [apply sec4_diag | split; [intros (H0 & H1 & H2 & H3); lra | intros H; repeat split; nra]].
Qed.

Theorem rt_wec m w x : Dom m x -> (wec4 (frameG m w x) <-> m ^ 2 <= 3 * w ^ 2).
Proof.
  intros Hx. eapply iff_trans; [apply (wec4_ext _ _ (fun k l => frame_einstein m w x k l Hx)) |].
  eapply iff_trans; [apply wec4_diag | split; [intros (H0 & H1 & H2 & H3); lra | intros H; repeat split; nra]].
Qed.

Theorem rt_dec m w x : Dom m x -> (dec4 (frameG m w x) <-> m ^ 2 <= 2 * w ^ 2).
Proof.
  intros Hx. eapply iff_trans; [apply (dec4_ext _ _ (fun k l => frame_einstein m w x k l Hx)) |].
  eapply iff_trans; [apply dec4_diag |].
  pose proof (RRle_abs (m ^ 2 - w ^ 2)) as Habs.
  split.
  - intros (_ & _ & _ & H3). lra.
  - intros H. repeat split; try nra; unfold Rabs; destruct (Rcase_abs _); nra.
Qed.

Theorem rt_all_conditions m w x : Dom m x -> (all_conditions (frameG m w x) <-> m ^ 2 <= 2 * w ^ 2).
Proof.
  intros Hx. unfold all_conditions. rewrite (rt_nec m w x Hx), (rt_wec m w x Hx), (rt_sec m w x Hx), (rt_dec m w x Hx).
  split; intros; nra.
Qed.

Lemma metric_ph m w x i j t : gR m w (upd x 2 t) i j = gR m w x i j.
Proof. apply InhomogeneousGodel.metric_ph. Qed.

(* g_phph = (q - 1)^2 (m^2 (q + 1)^2 - 4 w^2 (q - 1)^2) / (4 m^4 q^2) where q = e^(m r) *)
Lemma g22_value m w x : Dom m x ->
  gR m w x 2 2 = (exp (m * x 1%nat) - 1) ^ 2
                 * (m ^ 2 * (exp (m * x 1%nat) + 1) ^ 2 - 4 * w ^ 2 * (exp (m * x 1%nat) - 1) ^ 2)
                 / (4 * m ^ 4 * exp (m * x 1%nat) ^ 2).
Proof.
  intros [Hm Hr]. unfold gR, InhomogeneousGodel.gR, Dfn, Hfn, sinh, cosh. rewrite exp_Ropp.
  pose proof (exp_pos (m * x 1%nat)). field; split; lra.
Qed.

Theorem rt_circle_timelike m w x : Dom m x -> 2 * Rabs w + m < exp (m * x 1%nat) * (2 * Rabs w - m) ->
  gR m w x 2 2 < 0.
Proof.
  intros Hx Hq. rewrite g22_value by exact Hx. destruct Hx as (Hm & Hr).
  pose proof (exp_gt_1 _ (Rmult_lt_0_compat _ _ Hm Hr)) as He.
  pose proof (pow2_abs w) as Ew. pose proof (Rabs_pos w) as HW.
  set (q := exp (m * x 1%nat)) in *. set (W := Rabs w) in *. rewrite <- Ew. clearbody q W.
  assert (0 < m * (q + 1)) by nra.
  assert (m * (q + 1) < 2 * W * (q - 1)) by nra.
  assert (m ^ 2 * (q + 1) ^ 2 < 4 * W ^ 2 * (q - 1) ^ 2) by nra.
  assert ((q - 1) ^ 2 * (m ^ 2 * (q + 1) ^ 2 - 4 * W ^ 2 * (q - 1) ^ 2) < 0) by nra.
  assert (0 < / (4 * m ^ 4 * q ^ 2))
    by (apply Rinv_0_lt_compat; repeat apply Rmult_lt_0_compat; try lra; apply pow_lt; lra).
  unfold Rdiv. nra.
Qed.

Theorem rt_time_machine m w : 0 < m -> m ^ 2 < 4 * w ^ 2 ->
  exists x, Dom m x /\ forall t, gR m w (upd x 2 t) 2 2 < 0.
Proof.
  intros Hm Hmw. pose proof (pow2_abs w) as Ew. pose proof (Rabs_pos w) as HW0. set (W := Rabs w) in *.
  assert (HW : m < 2 * W) by nra.
  set (q0 := (2 * W + m) / (2 * W - m) + 1).
  assert (Hq0 : 1 < q0) by (unfold q0; assert (0 < (2 * W + m) / (2 * W - m)) by (apply Rdiv_lt_0_compat; lra); lra).
  pose (x0 := fun i : nat => if Nat.eqb i 1 then ln q0 / m else 0).
  assert (E1 : x0 1%nat = ln q0 / m) by reflexivity.
  assert (Hr : 0 < ln q0 / m) by (apply Rdiv_lt_0_compat; [rewrite <- ln_1; apply ln_increasing; lra | exact Hm]).
  assert (Hx0 : Dom m x0) by (split; [exact Hm | rewrite E1; exact Hr]).
  exists x0. split; [exact Hx0 |].
  intros t. rewrite metric_ph. apply rt_circle_timelike; [exact Hx0 |].
  rewrite E1. replace (m * (ln q0 / m)) with (ln q0) by (field; lra). rewrite exp_ln by lra.
  fold W. unfold q0. replace (((2 * W + m) / (2 * W - m) + 1) * (2 * W - m)) with ((2 * W + m) + (2 * W - m))
    by (field; lra). lra.
Qed.

Lemma g22_pos m w x : Dom m x -> 4 * w ^ 2 <= m ^ 2 -> 0 < gR m w x 2 2.
Proof.
  intros Hx Hmw. rewrite g22_value by exact Hx. destruct Hx as (Hm & Hr).
  pose proof (exp_gt_1 _ (Rmult_lt_0_compat _ _ Hm Hr)) as He.
  set (q := exp (m * x 1%nat)) in *; clearbody q.
  apply Rdiv_lt_0_compat; [| repeat apply Rmult_lt_0_compat; try lra; apply pow_lt; lra].
  apply Rmult_lt_0_compat; [nra |].
  assert (0 <= (m ^ 2 - 4 * w ^ 2) * (q - 1) ^ 2) by (apply Rmult_le_pos; nra).
  assert (0 < m ^ 2 * ((q + 1) ^ 2 - (q - 1) ^ 2)) by (apply Rmult_lt_0_compat; nra).
  lra.
Qed.

Theorem rt_slices_spacelike m w x v : Dom m x -> 4 * w ^ 2 <= m ^ 2 -> v 0%nat = 0 ->
  (v 1%nat <> 0 \/ v 2%nat <> 0 \/ v 3%nat <> 0) -> 0 < bil (gR m w x) v v.
Proof.
  intros Hx Hmw Hv0 Hv. pose proof (g22_pos m w x Hx Hmw) as Hg.
  apply InhomogeneousGodel.slices_spacelike; [unfold gR, InhomogeneousGodel.gR in Hg; lra | exact Hv0 | exact Hv].
Qed.

Theorem rt_no_closed_causal m w (c dc : R -> nat -> R) : 4 * w ^ 2 <= m ^ 2 ->
  (forall s, 0 <= s <= 1 -> Dom m (c s)) ->
  (forall s, 0 <= s <= 1 -> is_derive (fun u => c u 0%nat) s (dc s 0%nat)) ->
  (forall s, 0 <= s <= 1 -> bil (gR m w (c s)) (dc s) (dc s) <= 0) ->
  (forall s, 0 <= s <= 1 -> dc s 0%nat <> 0 \/ dc s 1%nat <> 0 \/ dc s 2%nat <> 0 \/ dc s 3%nat <> 0) ->
  c 1 0%nat <> c 0 0%nat.
Proof.
  intros Hmw HD Hcd Hcaus Hnz. apply (InhomogeneousGodel.no_closed_causal (Hfn m w) (Dfn m) c dc); try assumption.
  intros s Hs. pose proof (g22_pos m w (c s) (HD s Hs) Hmw) as Hg.
  unfold gR, InhomogeneousGodel.gR in Hg. lra.
Qed.

Corollary rt_wec_time_machine m w x : Dom m x -> wec4 (frameG m w x) ->
  exists y, Dom m y /\ forall t, gR m w (upd y 2 t) 2 2 < 0.
Proof.
  intros Hx Hw. apply (rt_wec m w x Hx) in Hw. destruct Hx as (Hm & _).
  apply rt_time_machine; [exact Hm | nra].
Qed.

Corollary rt_causal_no_wec m w x : Dom m x -> 4 * w ^ 2 <= m ^ 2 -> ~ wec4 (frameG m w x).
Proof. intros Hx Hmw Hw. apply (rt_wec m w x Hx) in Hw. destruct Hx as (Hm & _). nra. Qed.

Corollary rt_causal_nec m w x : Dom m x -> 4 * w ^ 2 <= m ^ 2 -> (nec4 (frameG m w x) <-> m ^ 2 = 4 * w ^ 2).
Proof. intros Hx Hmw. eapply iff_trans; [apply rt_nec, Hx | split; intros H; lra]. Qed.

End GodelType.
