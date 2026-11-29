(* frontier.v: theorems built on the type I conditions, the Maxwell stress tensor, the flat-slice theorem and its torus
   form, the curvature engine and its bridge to Coquelicot's partial derivatives, all of nacelle.v.
   1. Gram matrices of frames computed on Laurent polynomials, and orthonormal pairs from null pairs.
   2. Atoms bound by relations to Laurent polynomials in the other variables, and equality modulo them.
   3. The null, weak, strong and dominant conditions for every observer on an orthonormal frame, and the Maxwell
      stress tensor of any field, which meets all four.
   4. The Reissner-Nordstrom metric: its Einstein tensor, from the metric's own partial derivatives, is on the
      static observer's orthonormal frame 8 pi times the stress tensor of the Coulomb field of charge Q, which obeys
      both of Maxwell's equations, and meets all four conditions.
   5. Goedel's universe: its Einstein tensor is 8 pi times a stiff fluid of positive density, which meets all four
      conditions for every observer, and it holds closed timelike curves.
   6. The homogeneous Goedel-type universes of Reboucas and Tiomno: in every one where each observer sees a
      non-negative energy density there are closed timelike curves, and every one without closed causal curves has
      an observer who sees a negative energy density; the null condition and chronology hold together only on the
      boundary m^2 = 4 w^2 between them. *)

Require Import nacelle.
From Stdlib Require Import Reals Lra Psatz Lia List ZArith QArith Qreals FunctionalExtensionality.
From Coquelicot Require Import Coquelicot.

Local Open Scope R_scope.

(* 1. g(va, vb) as a Laurent polynomial, and its value *)
Definition gram (g : nat -> nat -> lp) (va vb : nat -> lp) : lp :=
  lsum4 (fun i => lsum4 (fun j => lp_mul (lp_mul (va i) (g i j)) (vb j))).

Definition metric_on (A O : list R) (g : nat -> nat -> lp) (va vb : nat -> lp) : R :=
  sum4 (fun i => sum4 (fun j => lev A O (va i) * lev A O (g i j) * lev A O (vb j))).

Lemma gram_ev A O g va vb : List.Forall (fun x => x <> 0) A -> lev A O (gram g va vb) = metric_on A O g va vb.
Proof.
  intros HA. unfold gram, metric_on, lsum4, sum4. rewrite !lev_add. rewrite !(lev_mul A O) by exact HA. reflexivity.
Qed.

Lemma gram_value A O wi g va vb t : List.Forall (fun x => x <> 0) A -> nth 0 O 1 ^ 2 = 1 - nth wi A 1 ->
  lp_eqb (lp_reduce wi (gram g va vb)) (lp_reduce wi t) = true -> metric_on A O g va vb = lev A O t.
Proof.
  intros HA Hc H. rewrite <- gram_ev by exact HA. unfold lp_eqb in H. apply (lp_zero_eq A O) in H.
  rewrite !lp_reduce_correct in H by assumption. exact H.
Qed.

Definition lp_m1 : lp := ((nil, nil), (-1) # 1) :: nil.
Definition lp_atoms (z : list Z) : lp := ((z, nil), 1 # 1) :: nil.

Lemma lev_m1 A O : lev A O lp_m1 = -1.
Proof. unfold lp_m1. cbn [lev]. rewrite mev_one. unfold Q2R. simpl. field. Qed.

Lemma lev_atoms A O z : lev A O (lp_atoms z) = zev A z.
Proof. unfold lp_atoms. cbn [lev]. unfold mev. cbn [fst snd]. rewrite nev_nil. unfold Q2R. simpl. field. Qed.

(* the value of a Laurent polynomial written out, at values written out *)
Ltac lev_lit := cbn [lev]; unfold mev; cbn [fst snd zev nev]; unfold Q2R; simpl.

(* a bilinear form on 4-vectors; a null pair with g(k, l) = -1 gives the orthonormal pair p k + q l, p k - q l
   whenever 2 p q = 1 *)
Definition bil (g : nat -> nat -> R) (u v : nat -> R) : R := sum4 (fun i => sum4 (fun j => u i * g i j * v j)).

Lemma bil_lin_l g u v w p q : bil g (fun i => p * u i + q * v i) w = p * bil g u w + q * bil g v w.
Proof. unfold bil, sum4. ring. Qed.

Lemma bil_lin_r g u v w p q : bil g u (fun j => p * v j + q * w j) = p * bil g u v + q * bil g u w.
Proof. unfold bil, sum4. ring. Qed.

Lemma bil_scal_l g u v c : bil g (fun i => c * u i) v = c * bil g u v.
Proof. unfold bil, sum4. ring. Qed.

Lemma bil_scal_r g u v c : bil g u (fun j => c * v j) = c * bil g u v.
Proof. unfold bil, sum4. ring. Qed.

Theorem null_pair_orthonormal g k l p q : bil g k k = 0 -> bil g l l = 0 -> bil g k l = -1 -> bil g l k = -1 ->
  2 * p * q = 1 ->
  bil g (fun i => p * k i + q * l i) (fun j => p * k j + q * l j) = -1 /\
  bil g (fun i => p * k i + - q * l i) (fun j => p * k j + - q * l j) = 1 /\
  bil g (fun i => p * k i + q * l i) (fun j => p * k j + - q * l j) = 0.
Proof.
  intros Hkk Hll Hkl Hlk Hpq. rewrite !bil_lin_l, !bil_lin_r, Hkk, Hll, Hkl, Hlk. repeat split; nra.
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
  intros HA. revert k. induction HA as [| x A Hx HA IH]; intros [| k]; simpl.
  - intros H. lra.
  - intros H. lra.
  - exact Hx.
  - apply IH.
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

(* two Laurent polynomials agree modulo the relations and c^2 = 1 - w, w the atom at wi *)
Definition same_rel (rels : list (nat * lp)) (wi : nat) (p t : lp) : bool :=
  lp_zero (lp_reduce wi (rel_normal rels (lp_add p (lp_neg t)))).

Lemma same_rel_correct A O rels wi : List.Forall (fun x => x <> 0) A -> nth 0 O 1 ^ 2 = 1 - nth wi A 1 ->
  rels_hold A O rels -> forall p t, same_rel rels wi p t = true -> lev A O p = lev A O t.
Proof.
  intros HA Hc Hrel p t H. unfold same_rel in H.
  destruct (lp_reduce wi (rel_normal rels (lp_add p (lp_neg t)))) as [| m q] eqn:E; [| discriminate].
  assert (H0 : lev A O (lp_reduce wi (rel_normal rels (lp_add p (lp_neg t)))) = 0) by (rewrite E; reflexivity).
  rewrite lp_reduce_correct in H0 by assumption.
  apply (rel_normal_zero A O rels) in H0; [| exact HA | exact Hrel].
  rewrite lev_add, lev_neg in H0. lra.
Qed.

(* the comparison by the relations alone, where no variable c is reduced *)
Definition same_rel0 (rels : list (nat * lp)) (p t : lp) : bool := lp_zero (rel_normal rels (lp_add p (lp_neg t))).

Lemma same_rel0_correct A O rels : List.Forall (fun x => x <> 0) A -> rels_hold A O rels ->
  forall p t, same_rel0 rels p t = true -> lev A O p = lev A O t.
Proof.
  intros HA Hrel p t H. unfold same_rel0 in H.
  destruct (rel_normal rels (lp_add p (lp_neg t))) as [| m q] eqn:E; [| discriminate].
  assert (H0 : lev A O (rel_normal rels (lp_add p (lp_neg t))) = 0) by (rewrite E; reflexivity).
  apply (rel_normal_zero A O rels) in H0; [| exact HA | exact Hrel].
  rewrite lev_add, lev_neg in H0. lra.
Qed.

(* the curvature check in two halves, the inverse compared by same as well, for an inverse that holds only modulo
   relations *)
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
  set (ev2 := fun (f : nat -> nat -> lp) a b => lev A O (f a b)).
  set (ev3 := fun (f : nat -> nat -> nat -> lp) a b k => lev A O (f a b k)).
  set (ev4 := fun (f : nat -> nat -> nat -> nat -> lp) a b k l => lev A O (f a b k l)).
  assert (Hdgi : forall a b k, (a < 4)%nat -> (b < 4)%nat -> (k < 4)%nat ->
                   lev A O (get3 dgiT a b k) = dgi (ev2 gi) (ev3 (get3 dgT)) a b k)
    by (intros; unfold dgiT; rewrite get3_tab3 by assumption; apply (ldgi_ev A O HA)).
  assert (HGam : forall l m k, (l < 4)%nat -> (m < 4)%nat -> (k < 4)%nat ->
                   lev A O (get3 GamT l m k) = Gam (ev2 gi) (ev3 (get3 dgT)) l m k)
    by (intros; unfold GamT; rewrite get3_tab3 by assumption; apply (lGam_ev A O HA)).
  assert (HdGam : forall l m k n, (l < 4)%nat -> (m < 4)%nat -> (k < 4)%nat -> (n < 4)%nat ->
                    lev A O (get4 dGamT l m k n) = dGam (ev2 gi) (ev3 (get3 dgT)) (ev4 (get4 ddgT)) l m k n)
    by (intros; unfold dGamT; rewrite get4_tab4 by assumption; apply (ldGam_ev A O HA); assumption).
  assert (HRic : forall m k, (m < 4)%nat -> (k < 4)%nat ->
                   lev A O (get2 RicT m k) = Ric (ev2 gi) (ev3 (get3 dgT)) (ev4 (get4 ddgT)) m k)
    by (intros; unfold RicT; rewrite get2_tab2 by assumption; apply (lRic_ev A O HA); assumption).
  assert (HRs : lev A O RsV = Rs (ev2 gi) (ev3 (get3 dgT)) (ev4 (get4 ddgT))) by (apply (lRs_ev A O HA); assumption).
  assert (HEin : forall m k, (m < 4)%nat -> (k < 4)%nat ->
                   lev A O (get2 EinT m k) = Ein (ev2 g) (ev2 gi) (ev3 (get3 dgT)) (ev4 (get4 ddgT)) m k)
    by (intros; unfold EinT; rewrite get2_tab2 by assumption; apply (lEin_ev A O HA); assumption).
  rewrite (lalong_ev A O HA g gi (get3 dgT) (get4 ddgT) (get2 EinT) va vb HEin).
  apply along_ext; intros; try reflexivity.
  - unfold ev3, dgT. rewrite get3_tab3 by assumption. reflexivity.
  - unfold ev4, ddgT. rewrite get4_tab4 by assumption. unfold dgT. rewrite get3_tab3 by assumption. reflexivity.
Qed.

(* the coordinate basis as Laurent polynomial vectors *)
Definition cb (a : nat) : nat -> lp := fun i => if Nat.eqb i a then lp_one else nil.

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
  - intros k H0 Hk. destruct (Hd k H0 Hk) as [H1 H2]. split.
    + rewrite EF. nra.
    + assert (E : eta4 (flux (fun a b => c * T a b) k) = c * c * eta4 (flux T k)) by (unfold eta4; rewrite !EF; ring).
      rewrite E. assert (0 < c * c) by nra. nra.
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
    pose proof (maxwell_energy_nonneg e1 e2 e3 b1 b2 b3) as Hu. split.
    - unfold flux, sum4, maxwellT, mP. cbn [Nat.eqb]. unfold eta4 in Hk.
      pose proof (cs3 (P1 e2 e3 b2 b3) (P2 e1 e3 b1 b3) (P3 e1 e2 b1 b2) (k 1%nat) (k 2%nat) (k 3%nat)) as Hcs.
      assert (Hm : (P1 e2 e3 b2 b3 * P1 e2 e3 b2 b3 + P2 e1 e3 b1 b3 * P2 e1 e3 b1 b3 + P3 e1 e2 b1 b2 * P3 e1 e2 b1 b2)
                   * (k 1%nat * k 1%nat + k 2%nat * k 2%nat + k 3%nat * k 3%nat)
                   <= (u e1 e2 e3 b1 b2 b3 * k 0%nat) * (u e1 e2 e3 b1 b2 b3 * k 0%nat)).
      { replace ((u e1 e2 e3 b1 b2 b3 * k 0%nat) * (u e1 e2 e3 b1 b2 b3 * k 0%nat))
          with ((u e1 e2 e3 b1 b2 b3 * u e1 e2 e3 b1 b2 b3) * (k 0%nat * k 0%nat)) by ring.
        apply Rmult_le_compat; nra. }
      pose proof (sq_le_nonneg _ _ (Rmult_le_pos _ _ Hu H0) (Rle_trans _ _ _ Hcs Hm)). lra.
    - rewrite maxwell_flux_norm. assert (0 <= u e1 e2 e3 b1 b2 b3 * u e1 e2 e3 b1 b2 b3
        - (P1 e2 e3 b2 b3 * P1 e2 e3 b2 b3 + P2 e1 e3 b1 b3 * P2 e1 e3 b1 b3 + P3 e1 e2 b1 b2 * P3 e1 e2 b1 b2)) by lra.
      nra. }
  pose proof (dec_wec _ Hd) as Hw.
  split; [apply wec_nec, Hw | split; [exact Hw | split; [apply traceless_sec; [apply maxwell_trace | exact Hw] | exact Hd]]].
Qed.

(* the identity matrix on the frame, a stiff fluid whose density and pressures are all 1, meets all four, the
   dominant one at its edge: every observer's flux has the observer's own norm *)
Lemma all_conditions_identity : all_conditions (fun a b => if Nat.eqb a b then 1 else 0).
Proof.
  unfold all_conditions, nec4, wec4, sec4, dec4, TQ, trT, flux, eta4, sum4. cbn [Nat.eqb].
  split; [| split; [| split]].
  - intros k _. nra.
  - intros k _. nra.
  - intros k Hk. nra.
  - intros k H0 Hk. split; nra.
Qed.

(* the conditions read a tensor at indices 0 to 3 alone *)
Lemma all_conditions_ext T T' : (forall a b, (a < 4)%nat -> (b < 4)%nat -> T a b = T' a b) ->
  all_conditions T -> all_conditions T'.
Proof.
  intros H (Hn & Hw & Hs & Hd).
  assert (EQ : forall k, TQ T' k = TQ T k) by (intros k; unfold TQ, sum4; rewrite !H by lia; reflexivity).
  assert (ET : trT T' = trT T) by (unfold trT; rewrite !H by lia; reflexivity).
  assert (EF : forall k a, (a < 4)%nat -> flux T' k a = flux T k a)
    by (intros k a Ha; unfold flux, sum4; rewrite !H by lia; reflexivity).
  split; [| split; [| split]].
  - intros k Hk. rewrite EQ. apply Hn, Hk.
  - intros k Hk. rewrite EQ. apply Hw, Hk.
  - intros k Hk. rewrite EQ, ET. apply Hs, Hk.
  - intros k H0 Hk. rewrite (EF k 0%nat) by lia.
    assert (E : eta4 (flux T' k) = eta4 (flux T k)) by (unfold eta4; rewrite !EF by lia; reflexivity).
    rewrite E. apply Hd; assumption.
Qed.

(* a diagonal tensor on the frame is of type I, and its null and weak conditions for every vector are the
   inequalities of nacelle.v's typeI_NEC and typeI_WEC on its entries *)
Definition diag4 (d0 d1 d2 d3 : R) (a b : nat) : R :=
  if Nat.eqb a b then match a with 0%nat => d0 | 1%nat => d1 | 2%nat => d2 | _ => d3 end else 0.

Lemma TQ_diag d0 d1 d2 d3 k : TQ (diag4 d0 d1 d2 d3) k = Tdiag d0 d1 d2 d3 (k 0%nat) (k 1%nat) (k 2%nat) (k 3%nat).
Proof. unfold TQ, sum4, diag4, Tdiag. cbn [Nat.eqb]. ring. Qed.

Lemma TQ_ext T T' : (forall a b, (a < 4)%nat -> (b < 4)%nat -> T a b = T' a b) -> forall k, TQ T k = TQ T' k.
Proof. intros H k. unfold TQ, sum4. rewrite !H by lia. reflexivity. Qed.

Lemma vec4 (k0 k1 k2 k3 : R) : { k : nat -> R | k 0%nat = k0 /\ k 1%nat = k1 /\ k 2%nat = k2 /\ k 3%nat = k3 }.
Proof. exists (fun i => match i with 0%nat => k0 | 1%nat => k1 | 2%nat => k2 | _ => k3 end). repeat split. Qed.

Lemma nec4_diag d0 d1 d2 d3 : nec4 (diag4 d0 d1 d2 d3) <-> 0 <= d0 + d1 /\ 0 <= d0 + d2 /\ 0 <= d0 + d3.
Proof.
  split.
  - intros H. apply (proj1 (typeI_NEC d0 d1 d2 d3)). intros k0 k1 k2 k3 Hk.
    destruct (vec4 k0 k1 k2 k3) as [k (E0 & E1 & E2 & E3)].
    pose proof (H k) as Hk'. rewrite TQ_diag, E0, E1, E2, E3 in Hk'. apply Hk'. unfold eta4. rewrite E0, E1, E2, E3. lra.
  - intros H k Hk. rewrite TQ_diag. apply (proj2 (typeI_NEC d0 d1 d2 d3) H). unfold eta4 in Hk. lra.
Qed.

Lemma wec4_diag d0 d1 d2 d3 : wec4 (diag4 d0 d1 d2 d3) <-> 0 <= d0 /\ 0 <= d0 + d1 /\ 0 <= d0 + d2 /\ 0 <= d0 + d3.
Proof.
  split.
  - intros H. apply (proj1 (typeI_WEC d0 d1 d2 d3)). intros k0 k1 k2 k3 Hk.
    destruct (vec4 k0 k1 k2 k3) as [k (E0 & E1 & E2 & E3)].
    pose proof (H k) as Hk'. rewrite TQ_diag, E0, E1, E2, E3 in Hk'. apply Hk'. unfold eta4. rewrite E0, E1, E2, E3. lra.
  - intros H k Hk. rewrite TQ_diag. apply (proj2 (typeI_WEC d0 d1 d2 d3) H). unfold eta4 in Hk. lra.
Qed.

Lemma nec4_ext T T' : (forall a b, (a < 4)%nat -> (b < 4)%nat -> T a b = T' a b) -> (nec4 T <-> nec4 T').
Proof.
  intros H. unfold nec4. split; intros Hn k Hk; [rewrite <- (TQ_ext T T' H) | rewrite (TQ_ext T T' H)]; apply Hn, Hk.
Qed.

Lemma wec4_ext T T' : (forall a b, (a < 4)%nat -> (b < 4)%nat -> T a b = T' a b) -> (wec4 T <-> wec4 T').
Proof.
  intros H. unfold wec4. split; intros Hn k Hk; [rewrite <- (TQ_ext T T' H) | rewrite (TQ_ext T T' H)]; apply Hn, Hk.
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
   variables c, M, Q, with f bound to 1 - 2 M / r + Q^2 / r^2 *)
Module ReissnerNordstrom.

Definition g_t (a b : nat) : lp :=
  match a, b with
  | 0%nat, 0%nat => (((0%Z :: 1%Z :: nil), nil), (-1) # 1) :: nil
  | 1%nat, 1%nat => (((0%Z :: (-1)%Z :: nil), nil), 1 # 1) :: nil
  | 2%nat, 2%nat => (((2%Z :: 0%Z :: (-1)%Z :: nil), nil), 1 # 1) :: nil
  | 3%nat, 3%nat => (((2%Z :: 0%Z :: 1%Z :: nil), nil), 1 # 1) :: nil
  | _, _ => nil
  end.

Definition gi_t (a b : nat) : lp :=
  match a, b with
  | 0%nat, 0%nat => (((0%Z :: (-1)%Z :: nil), nil), (-1) # 1) :: nil
  | 1%nat, 1%nat => (((0%Z :: 1%Z :: nil), nil), 1 # 1) :: nil
  | 2%nat, 2%nat => ((((-2)%Z :: 0%Z :: 1%Z :: nil), nil), 1 # 1) :: nil
  | 3%nat, 3%nat => ((((-2)%Z :: 0%Z :: (-1)%Z :: nil), nil), 1 # 1) :: nil
  | _, _ => nil
  end.

(* d f / d r = 2 M / r^2 - 2 Q^2 / r^3 and d w / d c = - 2 c *)
Definition f_r : lp :=
  ((((-3)%Z :: nil), (0 :: 0 :: 2 :: nil)%nat), (-2) # 1) :: ((((-2)%Z :: nil), (0 :: 1 :: nil)%nat), 2 # 1) :: nil.
Definition w_c : lp := (((nil, (1 :: nil)%nat)), (-2) # 1) :: nil.

Definition rules_t (k : nat) : list lp * list lp :=
  match k with
  | 1%nat => ((lp_one :: f_r :: nil :: nil), (nil :: nil :: nil :: nil))
  | 2%nat => ((nil :: nil :: w_c :: nil), (lp_one :: nil :: nil :: nil))
  | _ => ((nil :: nil :: nil :: nil), (nil :: nil :: nil :: nil))
  end.

(* f = Q^2 / r^2 - 2 M / r + 1 *)
Definition f_poly : lp :=
  ((((-2)%Z :: nil), (0 :: 0 :: 2 :: nil)%nat), 1 # 1) :: ((((-1)%Z :: nil), (0 :: 1 :: nil)%nat), (-2) # 1)
  :: ((nil, nil), 1 # 1) :: nil.

Definition rels : list (nat * lp) := (1%nat, f_poly) :: nil.

(* the Einstein tensor in coordinates: Q^2 / r^4 times f, - 1 / f, r^2 / w, r^2 w *)
Definition G_tt : lp := ((((-4)%Z :: 1%Z :: nil), (0 :: 0 :: 2 :: nil)%nat), 1 # 1) :: nil.
Definition G_rr : lp := ((((-4)%Z :: (-1)%Z :: nil), (0 :: 0 :: 2 :: nil)%nat), (-1) # 1) :: nil.
Definition G_cc : lp := ((((-2)%Z :: 0%Z :: (-1)%Z :: nil), (0 :: 0 :: 2 :: nil)%nat), 1 # 1) :: nil.
Definition G_pp : lp := ((((-2)%Z :: 0%Z :: 1%Z :: nil), (0 :: 0 :: 2 :: nil)%nat), 1 # 1) :: nil.

Definition target (a b : nat) : lp :=
  match a, b with
  | 0%nat, 0%nat => G_tt
  | 1%nat, 1%nat => G_rr
  | 2%nat, 2%nat => G_cc
  | 3%nat, 3%nat => G_pp
  | _, _ => nil
  end.

Definition frames_t : list ((nat -> lp) * (nat -> lp) * lp) :=
  flat_map (fun a => map (fun b => (cb a, cb b, target a b)) (seq 0 4)) (seq 0 4).

Lemma check : curv_check (same_rel rels 2) g_t gi_t rules_t frames_t = true.
Proof. vm_compute. reflexivity. Qed.

(* the Einstein tensor of g_t on two vectors, with the variables' values A and O *)
Definition einstein (A O : list R) (va vb : nat -> lp) : R :=
  along (fun a b => lev A O (g_t a b)) (fun a b => lev A O (gi_t a b))
    (fun a b k => lev A O (jet1 g_t rules_t a b k)) (fun a b k l => lev A O (jet2 g_t rules_t a b k l))
    (fun a => lev A O (va a)) (fun b => lev A O (vb b)).

Lemma frame_value A O : List.Forall (fun x => x <> 0) A -> nth 0 O 1 ^ 2 = 1 - nth 2 A 1 -> rels_hold A O rels ->
  forall va vb t, In (va, vb, t) frames_t -> einstein A O va vb = lev A O t.
Proof.
  intros HA Hc Hr. exact (proj2 (curv_check_correct (same_rel rels 2) (lev A O) A O g_t gi_t rules_t frames_t HA
    (same_rel_correct A O rels 2 HA Hc Hr) check)).
Qed.

Lemma in_frames a b : (a < 4)%nat -> (b < 4)%nat -> In (cb a, cb b, target a b) frames_t.
Proof.
  intros Ha Hb. unfold frames_t. apply in_flat_map. exists a. split; [apply in_seq; lia |].
  apply in_map_iff. exists b. split; [reflexivity | apply in_seq; lia].
Qed.

(* the components in coordinates: Q^2 / r^4 times f, - 1 / f, r^2 / w and r^2 w on the diagonal *)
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
  { intros kP [<- | []]. cbn [fst snd nth]. unfold f_poly. lev_lit.
    rewrite Hfr. field. exact Hr. }
  rewrite (frame_value _ _ HA Hc Hrel _ _ _ (in_frames a b Ha Hb)).
  destruct a as [| [| [| [| a]]]]; [| | | | lia]; destruct b as [| [| [| [| b]]]]; try lia;
    unfold target, G_value, G_tt, G_rr, G_cc, G_pp; cbn [Nat.eqb]; lev_lit;
    try reflexivity; field; repeat split; assumption.
Qed.

(* the variables as functions of the point x = (t, r, c, ph), outside r = 2 |M| and off the axis *)
Definition FA (M Q : R) : list ((nat -> R) -> R) :=
  ((fun x => x 1%nat) :: (fun x => 1 - 2 * M / x 1%nat + Q ^ 2 / x 1%nat ^ 2) :: (fun x => 1 - x 2%nat ^ 2) :: nil)%list.
Definition FO (M Q : R) : list ((nat -> R) -> R) := ((fun x => x 2%nat) :: (fun _ => M) :: (fun _ => Q) :: nil)%list.
Definition marks : list bool := (true :: true :: true :: nil)%list.
Definition Dom (M : R) (x : nat -> R) : Prop := 2 * Rabs M < x 1%nat /\ 0 < x 1%nat /\ -1 < x 2%nat < 1.

Lemma ok_t : metric_ok marks marks 3 3 g_t rules_t = true.
Proof. vm_compute. reflexivity. Qed.

Lemma lev_f_r r f w c M Q : r <> 0 -> lev (r :: f :: w :: nil) (c :: M :: Q :: nil) f_r = 2 * M / r ^ 2 - 2 * Q ^ 2 / r ^ 3.
Proof. intros Hr. unfold f_r. lev_lit. field. exact Hr. Qed.

Lemma lev_w_c r f w c M Q : lev (r :: f :: w :: nil) (c :: M :: Q :: nil) w_c = -2 * c.
Proof. unfold w_c. lev_lit. field. Qed.

Lemma f_positive M Q r : 2 * Rabs M < r -> 0 < r -> 0 < 1 - 2 * M / r + Q ^ 2 / r ^ 2.
Proof.
  intros H1 H2. pose proof (Rle_abs M).
  replace (1 - 2 * M / r + Q ^ 2 / r ^ 2) with (((r - 2 * M) * r + Q ^ 2) / r ^ 2) by (field; lra).
  apply Rdiv_lt_0_compat; [nra | apply pow_lt; lra].
Qed.

Lemma rules_ok M Q : rules_hold (FA M Q) (FO M Q) marks marks rules_t (Dom M).
Proof.
  split; [| split; [| split]].
  - intros x l (H1 & H2 & H3 & H4). destruct l as [| [| [| [| l]]]]; unfold Dom, upd; cbn [Nat.eqb].
    + apply filter_forall. intros t. repeat split; assumption.
    + apply filter_and; [apply open_gt; exact H1 |]. apply filter_and; [apply open_gt; exact H2 |].
      apply filter_forall. intros t. split; assumption.
    + apply filter_and; [apply filter_forall; intros t; exact H1 |].
      apply filter_and; [apply filter_forall; intros t; exact H2 |].
      apply filter_and; [apply open_gt; exact H3 | apply open_lt; exact H4].
    + apply filter_forall. intros t. repeat split; assumption.
    + apply filter_forall. intros t. repeat split; assumption.
  - intros x (H1 & H2 & H3 & H4). cbn [nacelle.at_point map FA]. pose proof (f_positive M Q _ H1 H2).
    repeat constructor; [lra | lra | nra].
  - intros x k i (H1 & H2 & H3 & H4) Hi _. cbn [length FA] in Hi.
    destruct i as [| [| [| i]]]; [| | | lia]; destruct k as [| [| [| [| k]]]];
      cbn [nth FA FO rules_t fst snd upd Nat.eqb nacelle.at_point map];
      rewrite ?lev_one, ?lev_f_r, ?lev_w_c by (intro; lra); cbn [lev];
      (auto_derive; [repeat split; try (intro; nra) | field; repeat split; try (intro; nra)]).
  - intros x k j (H1 & H2 & H3 & H4) Hj _. cbn [length FO] in Hj.
    destruct j as [| [| [| j]]]; [| | | lia]; destruct k as [| [| [| [| k]]]];
      cbn [nth FA FO rules_t fst snd upd Nat.eqb nacelle.at_point map]; rewrite ?lev_one; cbn [lev];
      (auto_derive; [repeat split; try (intro; nra) | field; repeat split; try (intro; nra)]).
Qed.

(* the Einstein tensor of the metric's partial derivatives in Coquelicot's sense, at every point of the domain *)
Theorem einstein_partials M Q x a b : Dom M x -> (a < 4)%nat -> (b < 4)%nat ->
  einstein_at g_t gi_t (FA M Q) (FO M Q) x (cb a) (cb b) =
  G_value (x 1%nat) (1 - 2 * M / x 1%nat + Q ^ 2 / x 1%nat ^ 2) (1 - x 2%nat ^ 2) Q a b.
Proof.
  intros Hx Ha Hb. rewrite (einstein_at_formal _ _ _ _ _ _ g_t gi_t (cb a) (cb b) x (rules_ok M Q) Hx ok_t).
  destruct Hx as (H1 & H2 & H3 & H4). pose proof (f_positive M Q _ H1 H2).
  cbn [nacelle.at_point map FA FO].
  apply (einstein_coords _ _ _ _ M); first [exact Ha | exact Hb | reflexivity | ring | (intro; nra)].
Qed.

(* the metric and the Einstein tensor at x in coordinates, and the static observer's frame e_t / sqrt f, sqrt f e_r,
   sqrt w e_c / r and e_ph / (r sqrt w) *)
Definition fval (M Q : R) (x : nat -> R) : R := 1 - 2 * M / x 1%nat + Q ^ 2 / x 1%nat ^ 2.
Definition wval (x : nat -> R) : R := 1 - x 2%nat ^ 2.
Definition gR (M Q : R) (x : nat -> R) (i j : nat) : R :=
  lev (nacelle.at_point (FA M Q) x) (nacelle.at_point (FO M Q) x) (g_t i j).
Definition GR (M Q : R) (x : nat -> R) (i j : nat) : R := einstein_at g_t gi_t (FA M Q) (FO M Q) x (cb i) (cb j).
Definition efr (M Q : R) (x : nat -> R) (a : nat) : nat -> R := fun i =>
  if Nat.eqb i a then
    match a with
    | 0%nat => / sqrt (fval M Q x)
    | 1%nat => sqrt (fval M Q x)
    | 2%nat => sqrt (wval x) / x 1%nat
    | _ => / (x 1%nat * sqrt (wval x))
    end
  else 0.

(* the Coulomb field of the charge, F_rt = Q / r^2 *)
Definition Fc (Q : R) (x : nat -> R) (a b : nat) : R :=
  match a, b with 1%nat, 0%nat => Q / x 1%nat ^ 2 | 0%nat, 1%nat => - (Q / x 1%nat ^ 2) | _, _ => 0 end.

(* the square roots of f and w, and the frame's sums at literal indices, with every value nonzero *)
Ltac roots M Q x Hx :=
  destruct Hx as (H1 & H2 & H3 & H4);
  let HF := fresh "HF" in let HW := fresh "HW" in
  pose proof (f_positive M Q _ H1 H2) as HF; change (0 < fval M Q x) in HF;
  assert (HW : 0 < wval x) by (unfold wval; nra);
  let EF := fresh "EF" in let EW := fresh "EW" in let PF := fresh "PF" in let PW := fresh "PW" in
  pose proof (sqrt_sqrt _ (Rlt_le _ _ HF)) as EF; pose proof (sqrt_lt_R0 _ HF) as PF;
  pose proof (sqrt_sqrt _ (Rlt_le _ _ HW)) as EW; pose proof (sqrt_lt_R0 _ HW) as PW;
  set (sF := sqrt (fval M Q x)) in *; set (sW := sqrt (wval x)) in *;
  clearbody sF sW; set (F := fval M Q x) in *; set (W := wval x) in *; clearbody F W.

Theorem frame_orthonormal M Q x a b : Dom M x -> (a < 4)%nat -> (b < 4)%nat ->
  bil (gR M Q x) (efr M Q x a) (efr M Q x b) = if Nat.eqb a b then (if Nat.eqb a 0 then -1 else 1) else 0.
Proof.
  intros Hx Ha Hb. unfold bil, sum4, efr, gR. cbn [nacelle.at_point map FA FO].
  change (1 - 2 * M / x 1%nat + Q ^ 2 / x 1%nat ^ 2) with (fval M Q x).
  change (1 - x 2%nat ^ 2) with (wval x).
  roots M Q x Hx.
  destruct a as [| [| [| [| a]]]]; [| | | | lia]; destruct b as [| [| [| [| b]]]]; try lia;
    cbn [Nat.eqb g_t]; lev_lit; rewrite <- ?EF, <- ?EW; field; repeat split; (intro; nra).
Qed.

Lemma frame_einstein M Q x a b : Dom M x -> (a < 4)%nat -> (b < 4)%nat ->
  bil (GR M Q x) (efr M Q x a) (efr M Q x b) = 2 * maxwellT (Q / x 1%nat ^ 2) 0 0 0 0 0 a b.
Proof.
  intros Hx Ha Hb. unfold bil, sum4, GR.
  rewrite !(einstein_partials M Q x _ _ Hx) by lia.
  unfold efr. change (1 - 2 * M / x 1%nat + Q ^ 2 / x 1%nat ^ 2) with (fval M Q x).
  change (1 - x 2%nat ^ 2) with (wval x).
  roots M Q x Hx.
  destruct a as [| [| [| [| a]]]]; [| | | | lia]; destruct b as [| [| [| [| b]]]]; try lia;
    cbn [Nat.eqb]; unfold G_value, maxwellT, mE, mP, u, E2, B2, P1, P2, P3; cbn [Nat.eqb];
    rewrite <- ?EF, <- ?EW; field; repeat split; (intro; nra).
Qed.

Lemma frame_field M Q x c d : Dom M x -> (c < 4)%nat -> (d < 4)%nat ->
  bil (Fc Q x) (efr M Q x c) (efr M Q x d) = Fof (Q / x 1%nat ^ 2) 0 0 0 0 0 c d.
Proof.
  intros Hx Hc Hd. unfold bil, sum4, efr, Fc.
  roots M Q x Hx.
  destruct c as [| [| [| [| c]]]]; [| | | | lia]; destruct d as [| [| [| [| d]]]]; try lia;
    cbn [Nat.eqb Fof]; rewrite <- ?EF, <- ?EW; field; repeat split; (intro; nra).
Qed.

(* the Einstein tensor of the metric's own partial derivatives is, on the static observer's orthonormal frame,
   8 pi times the stress tensor maxwell_of / (4 pi) of the Coulomb field on that frame *)
Theorem einstein_maxwell M Q x a b : Dom M x -> (a < 4)%nat -> (b < 4)%nat ->
  bil (GR M Q x) (efr M Q x a) (efr M Q x b)
  = 8 * PI * (maxwell_of (fun c d => bil (Fc Q x) (efr M Q x c) (efr M Q x d)) a b / (4 * PI)).
Proof.
  intros Hx Ha Hb.
  rewrite (maxwell_of_ext _ (Fof (Q / x 1%nat ^ 2) 0 0 0 0 0) a b)
    by first [assumption | (intros c d Hc Hd; apply frame_field; assumption)].
  rewrite maxwell_of_fields by assumption. rewrite frame_einstein by assumption.
  field. apply PI_neq0.
Qed.

(* and so the null, weak, strong and dominant conditions hold for every observer at every point outside r = 2 |M| *)
Theorem rn_all_conditions M Q x : Dom M x ->
  all_conditions (fun a b => bil (GR M Q x) (efr M Q x a) (efr M Q x b)).
Proof.
  intros Hx. apply (all_conditions_ext (fun a b => 2 * maxwellT (Q / x 1%nat ^ 2) 0 0 0 0 0 a b)).
  - intros a b Ha Hb. symmetry. apply frame_einstein; assumption.
  - apply all_conditions_scale; [lra | apply maxwell_all_conditions].
Qed.

(* Maxwell's equations for the Coulomb field on this metric.  The determinant by Laplace's expansion along the
   first row, the inverse metric at the point, the field with raised indices, and sqrt (- g) F^ab *)
Definition det3g (m : nat -> nat -> R) (r0 r1 r2 c0 c1 c2 : nat) : R :=
  m r0 c0 * (m r1 c1 * m r2 c2 - m r1 c2 * m r2 c1)
  - m r0 c1 * (m r1 c0 * m r2 c2 - m r1 c2 * m r2 c0)
  + m r0 c2 * (m r1 c0 * m r2 c1 - m r1 c1 * m r2 c0).
Definition det4 (m : nat -> nat -> R) : R :=
  m 0%nat 0%nat * det3g m 1 2 3 1 2 3 - m 0%nat 1%nat * det3g m 1 2 3 0 2 3
  + m 0%nat 2%nat * det3g m 1 2 3 0 1 3 - m 0%nat 3%nat * det3g m 1 2 3 0 1 2.
Definition vol (M Q : R) (y : nat -> R) : R := sqrt (- det4 (gR M Q y)).
Definition giR (M Q : R) (y : nat -> R) (i j : nat) : R :=
  lev (nacelle.at_point (FA M Q) y) (nacelle.at_point (FO M Q) y) (gi_t i j).
Definition Fup (M Q : R) (y : nat -> R) (a b : nat) : R :=
  sum4 (fun c => sum4 (fun d => giR M Q y a c * giR M Q y b d * Fc Q y c d)).
Definition cQ (Q : R) (a b : nat) : R := match a, b with 1%nat, 0%nat => - Q | 0%nat, 1%nat => Q | _, _ => 0 end.

Lemma det_rn M Q y : Dom M y -> det4 (gR M Q y) = - y 1%nat ^ 4.
Proof.
  intros Hy. unfold det4, det3g, gR. cbn [nacelle.at_point map FA FO g_t].
  change (1 - 2 * M / y 1%nat + Q ^ 2 / y 1%nat ^ 2) with (fval M Q y). change (1 - y 2%nat ^ 2) with (wval y).
  roots M Q y Hy. lev_lit. field. repeat split; (intro; nra).
Qed.

Lemma vol_rn M Q y : Dom M y -> vol M Q y = y 1%nat ^ 2.
Proof.
  intros Hy. unfold vol. rewrite det_rn by exact Hy.
  replace (- - y 1%nat ^ 4) with ((y 1%nat ^ 2) ^ 2) by ring. apply sqrt_pow2, pow2_ge_0.
Qed.

(* the flux density sqrt (- g) F^ab is the same at every point of the domain *)
Lemma density_const M Q y a b : Dom M y -> (a < 4)%nat -> (b < 4)%nat -> vol M Q y * Fup M Q y a b = cQ Q a b.
Proof.
  intros Hy Ha Hb. rewrite vol_rn by exact Hy. unfold Fup, sum4, giR, Fc. cbn [nacelle.at_point map FA FO].
  change (1 - 2 * M / y 1%nat + Q ^ 2 / y 1%nat ^ 2) with (fval M Q y). change (1 - y 2%nat ^ 2) with (wval y).
  roots M Q y Hy.
  destruct a as [| [| [| [| a]]]]; [| | | | lia]; destruct b as [| [| [| [| b]]]]; try lia;
    cbn [gi_t cQ]; lev_lit; field; repeat split; (intro; nra).
Qed.

(* the inhomogeneous equations d_a (sqrt (- g) F^ab) = 0, by Coquelicot's derivatives along each coordinate *)
Lemma flux_derive M Q x a b : Dom M x -> (a < 4)%nat -> (b < 4)%nat ->
  Derive (fun t => vol M Q (upd x a t) * Fup M Q (upd x a t) a b) (x a) = 0.
Proof.
  intros Hx Ha Hb. apply is_derive_unique.
  apply (is_derive_ext_loc (fun _ => cQ Q a b)); [| apply (is_derive_const (cQ Q a b))].
  destruct (rules_ok M Q) as [Hopen _].
  apply (filter_imp (fun t => Dom M (upd x a t))); [| exact (Hopen x a Hx)].
  intros t Ht. symmetry. apply density_const; assumption.
Qed.

Theorem maxwell_gauss M Q x b : Dom M x -> (b < 4)%nat ->
  sum4 (fun a => Derive (fun t => vol M Q (upd x a t) * Fup M Q (upd x a t) a b) (x a)) = 0.
Proof.
  intros Hx Hb. unfold sum4.
  rewrite (flux_derive M Q x 0 b), (flux_derive M Q x 1 b), (flux_derive M Q x 2 b), (flux_derive M Q x 3 b)
    by first [exact Hx | exact Hb | lia]. ring.
Qed.

(* the homogeneous equations d_l F_mn + d_m F_nl + d_n F_lm = 0 *)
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

(* Reissner-Nordstrom is an electrovacuum: the Einstein tensor of the metric's own partial derivatives is 8 pi
   times the stress tensor of a field that obeys both of Maxwell's equations, and it meets every condition *)
Corollary rn_electrovacuum M Q x : Dom M x ->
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
  intros Hx. assert (Hr : 0 < x 1%nat) by (destruct Hx as (_ & H & _); exact H).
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

Definition lp_of (e : rx) : lp := match rx_norm e with Some p => p | None => nil end.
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
Definition lq : lp := (((0%Z :: 1%Z :: nil), nil), 1 # 1) :: nil.
Definition l2q2 : lp := (((0%Z :: 2%Z :: nil), nil), 2 # 1) :: nil.
Definition rules_t (k : nat) : list lp * list lp :=
  match k with
  | 1%nat => ((nil :: lq :: l2q2 :: l2q2 :: nil), nil)
  | _ => ((nil :: nil :: nil :: nil :: nil), nil)
  end.

(* N = q^2 - 1 and P = q^2 + 1 *)
Definition lN : lp := ((nil, nil), (-1) # 1) :: (((0%Z :: 2%Z :: nil), nil), 1 # 1) :: nil.
Definition lP : lp := ((nil, nil), 1 # 1) :: (((0%Z :: 2%Z :: nil), nil), 1 # 1) :: nil.
Definition rels : list (nat * lp) := (2%nat, lN) :: (3%nat, lP) :: nil.

Definition frames_t : list ((nat -> lp) * (nat -> lp) * lp) :=
  flat_map (fun i => map (fun j => (cb i, cb j, lp_of (Gx i j))) (seq 0 4)) (seq 0 4).

Lemma inverse : inv_check (same_rel0 rels) g_t gi_t = true.
Proof. vm_compute. reflexivity. Qed.

Lemma check : curv_frames (same_rel0 rels) g_t gi_t rules_t frames_t = true.
Proof. vm_compute. reflexivity. Qed.

(* the variables as functions of the point, off the axis *)
Definition FA (a : R) : list ((nat -> R) -> R) :=
  ((fun _ => a) :: (fun x => exp (x 1%nat)) :: (fun x => exp (x 1%nat) ^ 2 - 1) :: (fun x => exp (x 1%nat) ^ 2 + 1)
   :: nil)%list.
Definition FO : list ((nat -> R) -> R) := nil.
Definition marksA : list bool := (true :: true :: true :: true :: nil)%list.
Definition Dom (a : R) (x : nat -> R) : Prop := 0 < a /\ 0 < x 1%nat.

Lemma ok_t : metric_ok marksA nil 4 0 g_t rules_t = true.
Proof. vm_compute. reflexivity. Qed.

Lemma exp_gt_1 t : 0 < t -> 1 < exp t.
Proof. intros H. rewrite <- exp_0. apply exp_increasing, H. Qed.

Lemma rules_ok a : rules_hold (FA a) FO marksA nil rules_t (Dom a).
Proof.
  split; [| split; [| split]].
  - intros x l (Ha & Hr). destruct l as [| [| l]]; unfold Dom, upd; cbn [Nat.eqb].
    + apply filter_forall. intros t. split; assumption.
    + apply filter_and; [apply filter_forall; intros t; exact Ha | apply open_gt; exact Hr].
    + apply filter_forall. intros t. split; assumption.
  - intros x (Ha & Hr). cbn [nacelle.at_point map FA]. pose proof (exp_gt_1 _ Hr) as He.
    repeat constructor; nra.
  - intros x k i (Ha & Hr) Hi _. cbn [length FA] in Hi.
    destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct k as [| [| k]];
      cbn [nth FA rules_t fst snd upd Nat.eqb nacelle.at_point map]; unfold lq, l2q2; lev_lit;
      (auto_derive; [repeat split | field]).
  - intros x k j _ Hj. cbn [length FO] in Hj. lia.
Qed.

Lemma at_nonzero a x : Dom a x -> List.Forall (fun v => v <> 0) (nacelle.at_point (FA a) x).
Proof. intros Hx. destruct (rules_ok a) as [_ [Hnz _]]. exact (Hnz x Hx). Qed.

Lemma at_rels a x : rels_hold (nacelle.at_point (FA a) x) nil rels.
Proof.
  intros kP [<- | [<- | []]]; cbn [fst snd nacelle.at_point map FA nth]; [unfold lN | unfold lP]; lev_lit; field.
Qed.

Lemma lev_lp_of A O e p : List.Forall (fun v => v <> 0) A -> rx_norm e = Some p -> lev A O (lp_of e) = rx_eval A O e.
Proof. intros HA H. unfold lp_of. rewrite H. symmetry. exact (rx_norm_correct A O HA e p H). Qed.

Lemma in_frames i j : (i < 4)%nat -> (j < 4)%nat -> In (cb i, cb j, lp_of (Gx i j)) frames_t.
Proof.
  intros Hi Hj. unfold frames_t. apply in_flat_map. exists i. split; [apply in_seq; lia |].
  apply in_map_iff. exists j. split; [reflexivity | apply in_seq; lia].
Qed.

(* the Einstein tensor of the metric's partial derivatives in Coquelicot's sense, at every point off the axis *)
Theorem einstein_partials a x i j : Dom a x -> (i < 4)%nat -> (j < 4)%nat ->
  einstein_at g_t gi_t (FA a) FO x (cb i) (cb j) = rx_eval (nacelle.at_point (FA a) x) nil (Gx i j).
Proof.
  intros Hx Hi Hj. rewrite (einstein_at_formal _ _ _ _ _ _ g_t gi_t (cb i) (cb j) x (rules_ok a) Hx ok_t).
  pose proof (at_nonzero a x Hx) as HA. change (nacelle.at_point FO x) with (@nil R).
  rewrite (curv_frames_correct (same_rel0 rels) (lev (nacelle.at_point (FA a) x) nil) _ nil g_t gi_t rules_t frames_t
    HA (same_rel0_correct _ nil rels HA (at_rels a x)) check (cb i) (cb j) _ (in_frames i j Hi Hj)).
  destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia;
    (eapply lev_lp_of; [exact HA | reflexivity]).
Qed.

(* gi_t is the metric's inverse at every point *)
Theorem inverse_at a x i j : Dom a x -> (i < 4)%nat -> (j < 4)%nat ->
  sum4 (fun k => lev (nacelle.at_point (FA a) x) nil (g_t i k) * lev (nacelle.at_point (FA a) x) nil (gi_t k j))
  = if Nat.eqb i j then 1 else 0.
Proof.
  intros Hx Hi Hj. pose proof (at_nonzero a x Hx) as HA.
  exact (inv_check_correct (same_rel0 rels) _ nil g_t gi_t HA (same_rel0_correct _ nil rels HA (at_rels a x)) inverse
           i j Hi Hj).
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

Lemma GR_eval a x i j : Dom a x -> (i < 4)%nat -> (j < 4)%nat ->
  GR a x i j = rx_eval (nacelle.at_point (FA a) x) nil (Gx i j).
Proof. intros Hx Hi Hj. apply einstein_partials; assumption. Qed.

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
  intros Hx Hk Hl. unfold bil, sum4. rewrite !(GR_eval a x) by first [exact Hx | lia].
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

(* on that frame G is 8 pi times a perfect fluid at rest, of density and pressure both 1 / (16 pi a^2) *)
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

(* the metric is the same at every ph, and the circle of ph about the axis is timelike where sinh r > 1 *)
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

(* Goedel's universe: on the fluid's orthonormal frame the Einstein tensor of the metric's own partial derivatives
   is 8 pi times a stiff fluid of positive density, which meets every condition for every observer, and through
   every point with sinh r > 1 the circle of ph, along which the metric does not change, is timelike *)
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

(* 6. The homogeneous Goedel-type universes of Reboucas and Tiomno,
   ds^2 = - (dt + H dph)^2 + dr^2 + D^2 dph^2 + dz^2, H = 2 w (cosh (m r) - 1) / m^2, D = sinh (m r) / m,
   for m > 0 and any w, Goedel's own at m^2 = 2 w^2.  The atoms are m, q = e^(m r) and N = q^2 - 1, bound by a
   relation, the other variable is w, H = w (q - 2 + 1 / q) / m^2 and D^2 = (q - 1 / q)^2 / (4 m^2). *)
Module GodelType.

#[local] Arguments exp : simpl never.

Definition Hrx : rx := RDiv (RMul (RO 0) (RAdd (RSub (RA 1) (RZ 2)) (RInv (RA 1)))) (RPow (RA 0) 2).
Definition D2rx : rx := RDiv (RPow (RSub (RA 1) (RInv (RA 1))) 2) (RMul (RZ 4) (RPow (RA 0) 2)).
Definition rhorx : rx := RSub (RMul (RZ 3) (RPow (RO 0) 2)) (RPow (RA 0) 2).

Definition gx (i j : nat) : rx :=
  match i, j with
  | 0%nat, 0%nat => RZ (-1)
  | 1%nat, 1%nat => RZ 1
  | 3%nat, 3%nat => RZ 1
  | 0%nat, 2%nat => RNeg Hrx
  | 2%nat, 0%nat => RNeg Hrx
  | 2%nat, 2%nat => RSub D2rx (RPow Hrx 2)
  | _, _ => RZ 0
  end.

Definition gix (i j : nat) : rx :=
  match i, j with
  | 0%nat, 0%nat => RSub (RDiv (RMul (RMul (RZ 4) (RPow (RO 0) 2)) (RPow (RSub (RA 1) (RZ 1)) 4))
                               (RMul (RPow (RA 0) 2) (RPow (RA 2) 2))) (RZ 1)
  | 0%nat, 2%nat => RDiv (RMul (RZ (-4)) (RMul (RO 0) (RMul (RA 1) (RPow (RSub (RA 1) (RZ 1)) 2)))) (RPow (RA 2) 2)
  | 2%nat, 0%nat => RDiv (RMul (RZ (-4)) (RMul (RO 0) (RMul (RA 1) (RPow (RSub (RA 1) (RZ 1)) 2)))) (RPow (RA 2) 2)
  | 2%nat, 2%nat => RDiv (RMul (RZ 4) (RMul (RPow (RA 0) 2) (RPow (RA 1) 2))) (RPow (RA 2) 2)
  | 1%nat, 1%nat => RZ 1
  | 3%nat, 3%nat => RZ 1
  | _, _ => RZ 0
  end.

(* the Einstein tensor in coordinates: G_tt = 3 w^2 - m^2, G_tph = (3 w^2 - m^2) H, G_rr = w^2,
   G_phph = w^2 D^2 + (3 w^2 - m^2) H^2 and G_zz = m^2 - w^2 *)
Definition Gx (i j : nat) : rx :=
  match i, j with
  | 0%nat, 0%nat => rhorx
  | 0%nat, 2%nat => RMul rhorx Hrx
  | 2%nat, 0%nat => RMul rhorx Hrx
  | 1%nat, 1%nat => RPow (RO 0) 2
  | 2%nat, 2%nat => RAdd (RMul (RPow (RO 0) 2) D2rx) (RMul rhorx (RPow Hrx 2))
  | 3%nat, 3%nat => RSub (RPow (RA 0) 2) (RPow (RO 0) 2)
  | _, _ => RZ 0
  end.

Definition g_t (i j : nat) : lp := Godel.lp_of (gx i j).
Definition gi_t (i j : nat) : lp := Godel.lp_of (gix i j).

(* d q / d r = m q and d N / d r = 2 m q^2 *)
Definition lmq : lp := (((1%Z :: 1%Z :: nil), nil), 1 # 1) :: nil.
Definition l2mq2 : lp := (((1%Z :: 2%Z :: nil), nil), 2 # 1) :: nil.
Definition rules_t (k : nat) : list lp * list lp :=
  match k with
  | 1%nat => ((nil :: lmq :: l2mq2 :: nil), (nil :: nil))
  | _ => ((nil :: nil :: nil :: nil), (nil :: nil))
  end.

Definition lN : lp := ((nil, nil), (-1) # 1) :: (((0%Z :: 2%Z :: nil), nil), 1 # 1) :: nil.
Definition rels : list (nat * lp) := (2%nat, lN) :: nil.

Definition frames_t : list ((nat -> lp) * (nat -> lp) * lp) :=
  flat_map (fun i => map (fun j => (cb i, cb j, Godel.lp_of (Gx i j))) (seq 0 4)) (seq 0 4).

Lemma inverse : inv_check (same_rel0 rels) g_t gi_t = true.
Proof. vm_compute. reflexivity. Qed.

Lemma check : curv_frames (same_rel0 rels) g_t gi_t rules_t frames_t = true.
Proof. vm_compute. reflexivity. Qed.

Definition FA (m : R) : list ((nat -> R) -> R) :=
  ((fun _ => m) :: (fun x => exp (m * x 1%nat)) :: (fun x => exp (m * x 1%nat) ^ 2 - 1) :: nil)%list.
Definition FO (w : R) : list ((nat -> R) -> R) := ((fun _ => w) :: nil)%list.
Definition marksA : list bool := (true :: true :: true :: nil)%list.
Definition marksO : list bool := (true :: nil)%list.
Definition Dom (m : R) (x : nat -> R) : Prop := 0 < m /\ 0 < x 1%nat.

Lemma ok_t : metric_ok marksA marksO 3 1 g_t rules_t = true.
Proof. vm_compute. reflexivity. Qed.

Lemma rules_ok m w : rules_hold (FA m) (FO w) marksA marksO rules_t (Dom m).
Proof.
  split; [| split; [| split]].
  - intros x l (Hm & Hr). destruct l as [| [| l]]; unfold Dom, upd; cbn [Nat.eqb].
    + apply filter_forall. intros t. split; assumption.
    + apply filter_and; [apply filter_forall; intros t; exact Hm | apply open_gt; exact Hr].
    + apply filter_forall. intros t. split; assumption.
  - intros x (Hm & Hr). cbn [nacelle.at_point map FA].
    pose proof (Godel.exp_gt_1 (m * x 1%nat) ltac:(nra)) as He. repeat constructor; nra.
  - intros x k i (Hm & Hr) Hi _. cbn [length FA] in Hi.
    destruct i as [| [| [| i]]]; [| | | lia]; destruct k as [| [| k]];
      cbn [nth FA FO rules_t fst snd upd Nat.eqb nacelle.at_point map]; unfold lmq, l2mq2; lev_lit;
      (auto_derive; [repeat split | field]).
  - intros x k j (Hm & Hr) Hj _. cbn [length FO] in Hj.
    destruct j as [| j]; [| lia]; destruct k as [| [| k]];
      cbn [nth FA FO rules_t fst snd upd Nat.eqb nacelle.at_point map]; lev_lit;
      (auto_derive; [repeat split | field]).
Qed.

Lemma at_nonzero m (w : R) x : Dom m x -> List.Forall (fun v => v <> 0) (nacelle.at_point (FA m) x).
Proof. intros Hx. destruct (rules_ok m w) as [_ [Hnz _]]. exact (Hnz x Hx). Qed.

Lemma at_rels m w x : rels_hold (nacelle.at_point (FA m) x) (nacelle.at_point (FO w) x) rels.
Proof. intros kP [<- | []]. cbn [fst snd nacelle.at_point map FA FO nth]. unfold lN. lev_lit. field. Qed.

Lemma in_frames i j : (i < 4)%nat -> (j < 4)%nat -> In (cb i, cb j, Godel.lp_of (Gx i j)) frames_t.
Proof.
  intros Hi Hj. unfold frames_t. apply in_flat_map. exists i. split; [apply in_seq; lia |].
  apply in_map_iff. exists j. split; [reflexivity | apply in_seq; lia].
Qed.

(* the Einstein tensor of the metric's partial derivatives in Coquelicot's sense, at every point off the axis *)
Theorem einstein_partials m w x i j : Dom m x -> (i < 4)%nat -> (j < 4)%nat ->
  einstein_at g_t gi_t (FA m) (FO w) x (cb i) (cb j)
  = rx_eval (nacelle.at_point (FA m) x) (nacelle.at_point (FO w) x) (Gx i j).
Proof.
  intros Hx Hi Hj. rewrite (einstein_at_formal _ _ _ _ _ _ g_t gi_t (cb i) (cb j) x (rules_ok m w) Hx ok_t).
  pose proof (at_nonzero m w x Hx) as HA.
  rewrite (curv_frames_correct (same_rel0 rels) (lev (nacelle.at_point (FA m) x) (nacelle.at_point (FO w) x)) _ _ g_t
    gi_t rules_t frames_t HA (same_rel0_correct _ _ rels HA (at_rels m w x)) check (cb i) (cb j) _ (in_frames i j Hi Hj)).
  destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia;
    (eapply Godel.lev_lp_of; [exact HA | reflexivity]).
Qed.

Theorem inverse_at m w x i j : Dom m x -> (i < 4)%nat -> (j < 4)%nat ->
  sum4 (fun k => lev (nacelle.at_point (FA m) x) (nacelle.at_point (FO w) x) (g_t i k)
                 * lev (nacelle.at_point (FA m) x) (nacelle.at_point (FO w) x) (gi_t k j))
  = if Nat.eqb i j then 1 else 0.
Proof.
  intros Hx Hi Hj. pose proof (at_nonzero m w x Hx) as HA.
  exact (inv_check_correct (same_rel0 rels) _ _ g_t gi_t HA (same_rel0_correct _ _ rels HA (at_rels m w x)) inverse
           i j Hi Hj).
Qed.

Definition gR (m w : R) (x : nat -> R) (i j : nat) : R :=
  lev (nacelle.at_point (FA m) x) (nacelle.at_point (FO w) x) (g_t i j).
Definition GR (m w : R) (x : nat -> R) (i j : nat) : R := einstein_at g_t gi_t (FA m) (FO w) x (cb i) (cb j).

Lemma gR_eval m w x i j : Dom m x -> (i < 4)%nat -> (j < 4)%nat ->
  gR m w x i j = rx_eval (nacelle.at_point (FA m) x) (nacelle.at_point (FO w) x) (gx i j).
Proof.
  intros Hx Hi Hj. unfold gR, g_t. pose proof (at_nonzero m w x Hx) as HA.
  destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia;
    (eapply Godel.lev_lp_of; [exact HA | reflexivity]).
Qed.

Lemma GR_eval m w x i j : Dom m x -> (i < 4)%nat -> (j < 4)%nat ->
  GR m w x i j = rx_eval (nacelle.at_point (FA m) x) (nacelle.at_point (FO w) x) (Gx i j).
Proof. intros Hx Hi Hj. apply einstein_partials; assumption. Qed.

(* the natural frame e0 = d_t, e1 = d_r, e2 = (d_ph - H d_t) / D and e3 = d_z, through q = e^(m r) *)
Definition efr (m w : R) (x : nat -> R) (k : nat) : nat -> R := fun i =>
  match k, i with
  | 0%nat, 0%nat => 1
  | 1%nat, 1%nat => 1
  | 2%nat, 0%nat => - (2 * w * (exp (m * x 1%nat) - 1) ^ 2 / (m * (exp (m * x 1%nat) ^ 2 - 1)))
  | 2%nat, 2%nat => 2 * m * exp (m * x 1%nat) / (exp (m * x 1%nat) ^ 2 - 1)
  | 3%nat, 3%nat => 1
  | _, _ => 0
  end.

Ltac qm_facts Hx :=
  destruct Hx as (Hm & Hr);
  let He := fresh "He" in pose proof (Godel.exp_gt_1 _ (Rmult_lt_0_compat _ _ Hm Hr)) as He;
  let q := fresh "q" in set (q := exp _) in *; clearbody q;
  let H2 := fresh "H2" in assert (H2 : 1 < q ^ 2) by nra.

Theorem frame_orthonormal m w x k l : Dom m x -> (k < 4)%nat -> (l < 4)%nat ->
  bil (gR m w x) (efr m w x k) (efr m w x l) = if Nat.eqb k l then (if Nat.eqb k 0 then -1 else 1) else 0.
Proof.
  intros Hx Hk Hl. unfold bil, sum4. rewrite !(gR_eval m w x) by first [exact Hx | lia].
  unfold efr. cbn [nacelle.at_point map FA FO]. qm_facts Hx.
  destruct k as [| [| [| [| k]]]]; [| | | | lia]; destruct l as [| [| [| [| l]]]]; try lia;
    cbn [Nat.eqb gx rx_eval nth Hrx D2rx]; field; repeat split; (intro; nra).
Qed.

(* on that frame G = diag (3 w^2 - m^2, w^2, w^2, m^2 - w^2) *)
Theorem frame_einstein m w x k l : Dom m x -> (k < 4)%nat -> (l < 4)%nat ->
  bil (GR m w x) (efr m w x k) (efr m w x l) = diag4 (3 * w ^ 2 - m ^ 2) (w ^ 2) (w ^ 2) (m ^ 2 - w ^ 2) k l.
Proof.
  intros Hx Hk Hl. unfold bil, sum4. rewrite !(GR_eval m w x) by first [exact Hx | lia].
  unfold efr, diag4. cbn [nacelle.at_point map FA FO]. qm_facts Hx.
  destruct k as [| [| [| [| k]]]]; [| | | | lia]; destruct l as [| [| [| [| l]]]]; try lia;
    cbn [Nat.eqb Gx rx_eval nth Hrx D2rx rhorx]; field; repeat split; (intro; nra).
Qed.

Definition frameG (m w : R) (x : nat -> R) (k l : nat) : R := bil (GR m w x) (efr m w x k) (efr m w x l).

(* the null condition holds for every observer exactly when m^2 <= 4 w^2, and the weak one when m^2 <= 3 w^2 *)
Theorem rt_nec m w x : Dom m x -> (nec4 (frameG m w x) <-> m ^ 2 <= 4 * w ^ 2).
Proof.
  intros Hx. eapply iff_trans.
  { apply (nec4_ext _ (diag4 (3 * w ^ 2 - m ^ 2) (w ^ 2) (w ^ 2) (m ^ 2 - w ^ 2))).
    intros k l Hk Hl. apply frame_einstein; assumption. }
  eapply iff_trans; [apply nec4_diag |].
  split; [intros (H1 & H2 & H3); lra | intros H; repeat split; nra].
Qed.

Theorem rt_wec m w x : Dom m x -> (wec4 (frameG m w x) <-> m ^ 2 <= 3 * w ^ 2).
Proof.
  intros Hx. eapply iff_trans.
  { apply (wec4_ext _ (diag4 (3 * w ^ 2 - m ^ 2) (w ^ 2) (w ^ 2) (m ^ 2 - w ^ 2))).
    intros k l Hk Hl. apply frame_einstein; assumption. }
  eapply iff_trans; [apply wec4_diag |].
  split; [intros (H0 & H1 & H2 & H3); lra | intros H; repeat split; nra].
Qed.

(* g_phph = (q - 1)^2 (m^2 (q + 1)^2 - 4 w^2 (q - 1)^2) / (4 m^4 q^2) *)
Lemma g22_value m w x : Dom m x ->
  gR m w x 2 2 = (exp (m * x 1%nat) - 1) ^ 2
                 * (m ^ 2 * (exp (m * x 1%nat) + 1) ^ 2 - 4 * w ^ 2 * (exp (m * x 1%nat) - 1) ^ 2)
                 / (4 * m ^ 4 * exp (m * x 1%nat) ^ 2).
Proof.
  intros Hx. rewrite gR_eval by first [exact Hx | lia]. cbn [nacelle.at_point map FA FO gx rx_eval nth Hrx D2rx].
  destruct Hx as (Hm & Hr). pose proof (exp_pos (m * x 1%nat)) as He. field; repeat split; (intro; nra).
Qed.

(* the circle of ph through a point where e^(m r) (2 |w| - m) > 2 |w| + m is timelike *)
Theorem rt_circle_timelike m w x : Dom m x -> 2 * Rabs w + m < exp (m * x 1%nat) * (2 * Rabs w - m) ->
  gR m w x 2 2 < 0.
Proof.
  intros Hx Hq. rewrite g22_value by exact Hx. destruct Hx as (Hm & Hr).
  pose proof (Godel.exp_gt_1 _ (Rmult_lt_0_compat _ _ Hm Hr)) as He.
  pose proof (pow2_abs w) as Ew. pose proof (Rabs_pos w) as HW.
  set (q := exp (m * x 1%nat)) in *. set (W := Rabs w) in *. rewrite <- Ew.
  assert (HA : 0 < m * (q + 1)) by nra.
  assert (H1 : m * (q + 1) < 2 * W * (q - 1)) by nra.
  assert (H2 : m ^ 2 * (q + 1) ^ 2 < 4 * W ^ 2 * (q - 1) ^ 2) by nra.
  assert (H3 : 0 < (q - 1) ^ 2) by nra.
  assert (H4 : (q - 1) ^ 2 * (m ^ 2 * (q + 1) ^ 2 - 4 * W ^ 2 * (q - 1) ^ 2) < 0) by nra.
  assert (H5 : 0 < / (4 * m ^ 4 * q ^ 2)) by (apply Rinv_0_lt_compat; apply Rmult_lt_0_compat; [apply Rmult_lt_0_compat; [lra | apply pow_lt; lra] | apply pow_lt; lra]).
  unfold Rdiv. nra.
Qed.

(* and for m^2 < 4 w^2 there is such a point: the universe holds closed timelike curves *)
Theorem rt_time_machine m w : 0 < m -> m ^ 2 < 4 * w ^ 2 -> exists x, Dom m x /\ gR m w x 2 2 < 0.
Proof.
  intros Hm Hmw. pose proof (pow2_abs w) as Ew. pose proof (Rabs_pos w) as HW0. set (W := Rabs w) in *.
  assert (HW : m < 2 * W) by nra.
  set (q0 := (2 * W + m) / (2 * W - m) + 1).
  assert (Hq0 : 1 < q0) by (unfold q0; assert (0 < (2 * W + m) / (2 * W - m)) by (apply Rdiv_lt_0_compat; lra); lra).
  pose (x0 := fun i : nat => if Nat.eqb i 1 then ln q0 / m else 0).
  assert (E1 : x0 1%nat = ln q0 / m) by reflexivity.
  assert (Hr : 0 < ln q0 / m) by (apply Rdiv_lt_0_compat; [rewrite <- ln_1; apply ln_increasing; lra | exact Hm]).
  exists x0. split; [split; [exact Hm | rewrite E1; exact Hr] |].
  apply rt_circle_timelike; [split; [exact Hm | rewrite E1; exact Hr] |].
  rewrite E1. replace (m * (ln q0 / m)) with (ln q0) by (field; lra). rewrite exp_ln by lra.
  fold W. unfold q0. replace (((2 * W + m) / (2 * W - m) + 1) * (2 * W - m)) with ((2 * W + m) + (2 * W - m))
    by (field; lra). lra.
Qed.

(* for m^2 >= 4 w^2 g_phph > 0, so the surfaces of constant t are spacelike *)
Lemma g22_pos m w x : Dom m x -> 4 * w ^ 2 <= m ^ 2 -> 0 < gR m w x 2 2.
Proof.
  intros Hx Hmw. rewrite g22_value by exact Hx. destruct Hx as (Hm & Hr).
  pose proof (Godel.exp_gt_1 _ (Rmult_lt_0_compat _ _ Hm Hr)) as He. set (q := exp (m * x 1%nat)) in *.
  apply Rdiv_lt_0_compat; [| apply Rmult_lt_0_compat; [apply Rmult_lt_0_compat; [lra | apply pow_lt; lra] | apply pow_lt; lra]].
  apply Rmult_lt_0_compat; [nra |].
  assert (0 <= (m ^ 2 - 4 * w ^ 2) * (q - 1) ^ 2) by (apply Rmult_le_pos; nra).
  assert (0 < m ^ 2 * ((q + 1) ^ 2 - (q - 1) ^ 2)) by (apply Rmult_lt_0_compat; nra).
  nra.
Qed.

Theorem rt_slices_spacelike m w x v : Dom m x -> 4 * w ^ 2 <= m ^ 2 -> v 0%nat = 0 ->
  (v 1%nat <> 0 \/ v 2%nat <> 0 \/ v 3%nat <> 0) -> 0 < bil (gR m w x) v v.
Proof.
  intros Hx Hmw H0 Hv. pose proof (g22_pos m w x Hx Hmw) as Hg.
  unfold bil, sum4. rewrite H0. set (G22 := gR m w x 2 2) in *.
  rewrite !(gR_eval m w x) by first [exact Hx | lia]. cbn [nacelle.at_point map FA FO gx rx_eval nth].
  destruct Hv as [H | [H | H]]; pose proof (Rsqr_pos_lt _ H) as P; unfold Rsqr in P;
    pose proof (Rle_0_sqr (v 1%nat)); pose proof (Rle_0_sqr (v 3%nat)); unfold Rsqr in *;
    assert (0 <= G22 * (v 2%nat * v 2%nat)) by (apply Rmult_le_pos; [lra | nra]); nra.
Qed.

(* no closed causal curve: along a curve whose tangent is causal and nonzero, t never returns to its value *)
Theorem rt_no_closed_causal m w (c dc : R -> nat -> R) : 4 * w ^ 2 <= m ^ 2 ->
  (forall s, 0 <= s <= 1 -> Dom m (c s)) ->
  (forall s, 0 <= s <= 1 -> is_derive (fun u => c u 0%nat) s (dc s 0%nat)) ->
  (forall s, 0 <= s <= 1 -> bil (gR m w (c s)) (dc s) (dc s) <= 0) ->
  (forall s, 0 <= s <= 1 -> dc s 0%nat <> 0 \/ dc s 1%nat <> 0 \/ dc s 2%nat <> 0 \/ dc s 3%nat <> 0) ->
  c 1 0%nat <> c 0 0%nat.
Proof.
  intros Hmw HD Hd Hc Hn E.
  assert (D1 : forall s, Rmin 0 1 < s < Rmax 0 1 -> is_derive (fun u => c u 0%nat) s (dc s 0%nat)).
  { intros s Hs. rewrite Rmin_left, Rmax_right in Hs by lra. apply Hd. lra. }
  assert (D2 : forall s, Rmin 0 1 <= s <= Rmax 0 1 -> continuity_pt (fun u => c u 0%nat) s).
  { intros s Hs. rewrite Rmin_left, Rmax_right in Hs by lra. apply derivable_continuous_pt.
    exists (dc s 0%nat). unfold derivable_pt_abs. apply is_derive_Reals, Hd, Hs. }
  destruct (MVT_gen (fun u => c u 0%nat) 0 1 (fun s => dc s 0%nat) D1 D2) as [s [Hs Hmvt]].
  cbv zeta beta in Hs, Hmvt. rewrite Rmin_left, Rmax_right in Hs by lra. rewrite E in Hmvt.
  assert (H0 : dc s 0%nat = 0) by lra.
  destruct (Hn s Hs) as [H | Hv]; [contradiction |].
  pose proof (rt_slices_spacelike m w (c s) (dc s) (HD s Hs) Hmw H0 Hv). pose proof (Hc s Hs). lra.
Qed.

(* every member in which each observer sees a non-negative energy density holds closed timelike curves, and every
   member without closed causal curves has an observer who sees a negative one; there the null condition holds
   only on the boundary m^2 = 4 w^2 *)
Corollary rt_wec_time_machine m w x : Dom m x -> wec4 (frameG m w x) -> exists y, Dom m y /\ gR m w y 2 2 < 0.
Proof.
  intros Hx Hw. apply (rt_wec m w x Hx) in Hw. destruct Hx as (Hm & _).
  apply rt_time_machine; [exact Hm | nra].
Qed.

Corollary rt_causal_no_wec m w x : Dom m x -> 4 * w ^ 2 <= m ^ 2 -> ~ wec4 (frameG m w x).
Proof. intros Hx Hmw Hw. apply (rt_wec m w x Hx) in Hw. destruct Hx as (Hm & _). nra. Qed.

Corollary rt_causal_nec m w x : Dom m x -> 4 * w ^ 2 <= m ^ 2 -> (nec4 (frameG m w x) <-> m ^ 2 = 4 * w ^ 2).
Proof.
  intros Hx Hmw. eapply iff_trans; [apply rt_nec, Hx |]. split; intros H; lra.
Qed.

End GodelType.

Definition ig_g_lp (i j : nat) : lp := Godel.lp_of (match i, j with | 0%nat, 0%nat => RZ (-1) | 1%nat, 1%nat => RZ 1 | 3%nat, 3%nat => RZ 1 | 0%nat, 2%nat => RNeg (RO 0) | 2%nat, 0%nat => RNeg (RO 0) | 2%nat, 2%nat => RSub (RPow (RA 0) 2) (RPow (RO 0) 2) | _, _ => RZ 0 end).

Definition ig_gi_lp (i j : nat) : lp := Godel.lp_of (match i, j with | 0%nat, 0%nat => RSub (RDiv (RPow (RO 0) 2) (RPow (RA 0) 2)) (RZ 1) | 0%nat, 2%nat => RNeg (RDiv (RO 0) (RPow (RA 0) 2)) | 2%nat, 0%nat => RNeg (RDiv (RO 0) (RPow (RA 0) 2)) | 2%nat, 2%nat => RInv (RPow (RA 0) 2) | 1%nat, 1%nat => RZ 1 | 3%nat, 3%nat => RZ 1 | _, _ => RZ 0 end).

Definition ig_flp (k i : nat) : lp := Godel.lp_of (match k, i with | 0%nat, 0%nat => RZ 1 | 1%nat, 1%nat => RZ 1 | 2%nat, 0%nat => RNeg (RDiv (RO 0) (RA 0)) | 2%nat, 2%nat => RInv (RA 0) | 3%nat, 3%nat => RZ 1 | _, _ => RZ 0 end).

Definition ig_rules (k : nat) : list lp * list lp := match k with | 1%nat => ((Godel.lp_of (RO 3) :: nil), (Godel.lp_of (RO 1) :: Godel.lp_of (RO 2) :: nil :: Godel.lp_of (RO 4) :: nil :: nil)) | _ => ((nil :: nil), (nil :: nil :: nil :: nil :: nil :: nil)) end.

Definition ig_Tx (k l : nat) : rx := let Omx := RDiv (RO 1) (RMul (RZ 2) (RA 0)) in let Om1x := RDiv (RSub (RMul (RO 2) (RA 0)) (RMul (RO 1) (RO 3))) (RMul (RZ 2) (RPow (RA 0) 2)) in let kapx := RDiv (RO 4) (RA 0) in match k, l with | 0%nat, 0%nat => RSub (RMul (RZ 3) (RPow Omx 2)) kapx | 0%nat, 2%nat => Om1x | 2%nat, 0%nat => Om1x | 1%nat, 1%nat => RPow Omx 2 | 2%nat, 2%nat => RPow Omx 2 | 3%nat, 3%nat => RSub kapx (RPow Omx 2) | _, _ => RZ 0 end.

Definition ig_frames : list ((nat -> lp) * (nat -> lp) * lp) := flat_map (fun k => map (fun l => (ig_flp k, ig_flp l, Godel.lp_of (ig_Tx k l))) (seq 0 4)) (seq 0 4).

Lemma ig_curv_ok : curv_check lp_eqb ig_g_lp ig_gi_lp ig_rules ig_frames = true /\ metric_ok (true :: nil) (true :: true :: false :: true :: false :: nil) 1 5 ig_g_lp ig_rules = true. Proof. split; vm_compute; reflexivity. Qed.

Definition ig_g (H D : R -> R) (x : nat -> R) (i j : nat) : R := match i, j with | 0%nat, 0%nat => -1 | 1%nat, 1%nat => 1 | 3%nat, 3%nat => 1 | 0%nat, 2%nat => - H (x 1%nat) | 2%nat, 0%nat => - H (x 1%nat) | 2%nat, 2%nat => D (x 1%nat) ^ 2 - H (x 1%nat) ^ 2 | _, _ => 0 end.

Definition ig_gi (H D : R -> R) (x : nat -> R) (i j : nat) : R := match i, j with | 0%nat, 0%nat => H (x 1%nat) ^ 2 / D (x 1%nat) ^ 2 - 1 | 0%nat, 2%nat => - H (x 1%nat) / D (x 1%nat) ^ 2 | 2%nat, 0%nat => - H (x 1%nat) / D (x 1%nat) ^ 2 | 2%nat, 2%nat => / D (x 1%nat) ^ 2 | 1%nat, 1%nat => 1 | 3%nat, 3%nat => 1 | _, _ => 0 end.

Definition ig_efr (H D : R -> R) (x : nat -> R) (k i : nat) : R := match k, i with | 0%nat, 0%nat => 1 | 1%nat, 1%nat => 1 | 2%nat, 0%nat => - H (x 1%nat) / D (x 1%nat) | 2%nat, 2%nat => / D (x 1%nat) | 3%nat, 3%nat => 1 | _, _ => 0 end.

Definition ig_Gfr (H D : R -> R) (x : nat -> R) (k l : nat) : R := along (ig_g H D x) (ig_gi H D x) (fun i j m => Derive (fun t => ig_g H D (upd x m t) i j) (x m)) (fun i j m n => Derive (fun t => Derive (fun t1 => ig_g H D (upd (upd x n t) m t1) i j) (upd x n t m)) (x n)) (ig_efr H D x k) (ig_efr H D x l).

Definition ig_Tval (w wp K : R) (k l : nat) : R := match k, l with | 0%nat, 0%nat => 3 * w ^ 2 - K | 0%nat, 2%nat => wp | 2%nat, 0%nat => wp | 1%nat, 1%nat => w ^ 2 | 2%nat, 2%nat => w ^ 2 | 3%nat, 3%nat => K - w ^ 2 | _, _ => 0 end.


Lemma ig_rules_hold (H H1 H2 D D1 D2 : R -> R) (a b : R) : (forall r, a < r < b -> 0 < D r) -> (forall r, a < r < b -> is_derive H r (H1 r) /\ is_derive H1 r (H2 r) /\ is_derive D r (D1 r) /\ is_derive D1 r (D2 r)) -> rules_hold ((fun y : nat -> R => D (y 1%nat)) :: nil) ((fun y : nat -> R => H (y 1%nat)) :: (fun y : nat -> R => H1 (y 1%nat)) :: (fun y : nat -> R => H2 (y 1%nat)) :: (fun y : nat -> R => D1 (y 1%nat)) :: (fun y : nat -> R => D2 (y 1%nat)) :: nil) (true :: nil) (true :: true :: false :: true :: false :: nil) ig_rules (fun y : nat -> R => a < y 1%nat < b). Proof. intros HD Hder. split; [| split; [| split]]. - intros y m [Hya Hyb]. destruct m as [| [| m]]; unfold upd; cbn [Nat.eqb]. + apply filter_forall; intros t; split; assumption. + apply filter_and; [apply open_gt; exact Hya | apply open_lt; exact Hyb]. + apply filter_forall; intros t; split; assumption. - intros y Hy. cbn [nacelle.at_point map]. pose proof (HD _ Hy). repeat constructor; lra. - intros y m i Hy Hi _. cbn [length] in Hi. destruct i as [| i]; [| lia]. destruct (Hder _ Hy) as (_ & _ & HD1 & _). assert (HAy : List.Forall (fun v => v <> 0) (D (y 1%nat) :: nil)) by (pose proof (HD _ Hy); repeat constructor; lra). destruct m as [| [| m]]; cbn [nth ig_rules fst snd upd Nat.eqb nacelle.at_point map]; [cbn [lev]; eapply is_derive_eq; [| apply is_derive_const]; reflexivity | apply (is_derive_eq _ _ (D1 (y 1%nat))); [erewrite Godel.lev_lp_of; [| exact HAy | reflexivity]; cbn [rx_eval nth]; field | exact HD1] | cbn [lev]; eapply is_derive_eq; [| apply is_derive_const]; reflexivity]. - intros y m j Hy Hj Hm. cbn [length] in Hj. destruct (Hder _ Hy) as (HH1 & HH2 & _ & HD2). assert (HAy : List.Forall (fun v => v <> 0) (D (y 1%nat) :: nil)) by (pose proof (HD _ Hy); repeat constructor; lra). destruct j as [| [| [| [| [| j]]]]]; [| | cbn [nth] in Hm; discriminate | | cbn [nth] in Hm; discriminate | lia]; destruct m as [| [| m]]; cbn [nth ig_rules fst snd upd Nat.eqb nacelle.at_point map]; try solve [cbn [lev]; eapply is_derive_eq; [| apply is_derive_const]; reflexivity]. + apply (is_derive_eq _ _ (H1 (y 1%nat))); [erewrite Godel.lev_lp_of; [| exact HAy | reflexivity]; cbn [rx_eval nth]; field | exact HH1]. + apply (is_derive_eq _ _ (H2 (y 1%nat))); [erewrite Godel.lev_lp_of; [| exact HAy | reflexivity]; cbn [rx_eval nth]; field | exact HH2]. + apply (is_derive_eq _ _ (D2 (y 1%nat))); [erewrite Godel.lev_lp_of; [| exact HAy | reflexivity]; cbn [rx_eval nth]; field | exact HD2]. Qed.

Lemma ig_g_eq (H H1 H2 D D1 D2 : R -> R) (y : nat -> R) (i j : nat) : (i < 4)%nat -> (j < 4)%nat -> ig_g H D y i j = lev (nacelle.at_point ((fun z : nat -> R => D (z 1%nat)) :: nil) y) (nacelle.at_point ((fun z : nat -> R => H (z 1%nat)) :: (fun z : nat -> R => H1 (z 1%nat)) :: (fun z : nat -> R => H2 (z 1%nat)) :: (fun z : nat -> R => D1 (z 1%nat)) :: (fun z : nat -> R => D2 (z 1%nat)) :: nil) y) (ig_g_lp i j). Proof. intros Hi Hj. destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia; match goal with |- _ = lev _ _ ?e => set (p := e); vm_compute in (value of p); subst p end; unfold ig_g; cbn [nacelle.at_point map]; lev_lit; field. Qed.

Lemma ig_Gfr_eq (H H1 H2 D D1 D2 : R -> R) (a b : R) (x : nat -> R) (k l : nat) : (forall r, a < r < b -> 0 < D r) -> (forall r, a < r < b -> is_derive H r (H1 r) /\ is_derive H1 r (H2 r) /\ is_derive D r (D1 r) /\ is_derive D1 r (D2 r)) -> a < x 1%nat < b -> (k < 4)%nat -> (l < 4)%nat -> ig_Gfr H D x k l = ig_Tval (H1 (x 1%nat) / (2 * D (x 1%nat))) ((H2 (x 1%nat) * D (x 1%nat) - H1 (x 1%nat) * D1 (x 1%nat)) / (2 * D (x 1%nat) ^ 2)) (D2 (x 1%nat) / D (x 1%nat)) k l. Proof. intros HD Hder Hx Hk Hl. set (FA := (fun y : nat -> R => D (y 1%nat)) :: nil). set (FO := (fun y : nat -> R => H (y 1%nat)) :: (fun y : nat -> R => H1 (y 1%nat)) :: (fun y : nat -> R => H2 (y 1%nat)) :: (fun y : nat -> R => D1 (y 1%nat)) :: (fun y : nat -> R => D2 (y 1%nat)) :: nil). set (Dom := fun y : nat -> R => a < y 1%nat < b). pose proof (ig_rules_hold H H1 H2 D D1 D2 a b HD Hder) as Hrules. destruct ig_curv_ok as [Hchk Hok]. pose proof (HD _ Hx) as HDr. assert (HA : List.Forall (fun v => v <> 0) (nacelle.at_point FA x)) by (cbn [nacelle.at_point map FA]; repeat constructor; lra). assert (HE : ig_Gfr H D x k l = einstein_at ig_g_lp ig_gi_lp FA FO x (ig_flp k) (ig_flp l)). { unfold ig_Gfr, einstein_at. apply along_ext. - intros i j Hi Hj. apply (ig_g_eq H H1 H2 D D1 D2); assumption. - intros i j Hi Hj. destruct i as [| [| [| [| i]]]]; [| | | | lia]; destruct j as [| [| [| [| j]]]]; try lia; unfold ig_gi_lp; try (erewrite Godel.lev_lp_of; [| exact HA | reflexivity]); unfold ig_gi, FA, FO; cbn [lev rx_eval nth nacelle.at_point map]; field; repeat split; intro; nra. - intros i j m Hi Hj _. f_equal. apply functional_extensionality. intros t. apply (ig_g_eq H H1 H2 D D1 D2); assumption. - intros i j m n Hi Hj _ _. f_equal. apply functional_extensionality. intros t. f_equal. apply functional_extensionality. intros t1. apply (ig_g_eq H H1 H2 D D1 D2); assumption. - intros i Hi. destruct k as [| [| [| [| k]]]]; [| | | | lia]; destruct i as [| [| [| [| i]]]]; try lia; unfold ig_flp; try (erewrite Godel.lev_lp_of; [| exact HA | reflexivity]); unfold ig_efr, FA, FO; cbn [lev rx_eval nth nacelle.at_point map]; field; repeat split; intro; nra. - intros i Hi. destruct l as [| [| [| [| l]]]]; [| | | | lia]; destruct i as [| [| [| [| i]]]]; try lia; unfold ig_flp; try (erewrite Godel.lev_lp_of; [| exact HA | reflexivity]); unfold ig_efr, FA, FO; cbn [lev rx_eval nth nacelle.at_point map]; field; repeat split; intro; nra. } rewrite HE, (einstein_at_formal FA FO (true :: nil) (true :: true :: false :: true :: false :: nil) ig_rules Dom ig_g_lp ig_gi_lp (ig_flp k) (ig_flp l) x Hrules Hx Hok). assert (Hin : In (ig_flp k, ig_flp l, Godel.lp_of (ig_Tx k l)) ig_frames). { unfold ig_frames. apply in_flat_map. exists k. split; [apply in_seq; lia |]. apply in_map_iff. exists l. split; [reflexivity | apply in_seq; lia]. } rewrite (proj2 (curv_check_correct lp_eqb (lev (nacelle.at_point FA x) (nacelle.at_point FO x)) _ _ ig_g_lp ig_gi_lp ig_rules ig_frames HA (lp_zero_eq _ _) Hchk) _ _ _ Hin). destruct k as [| [| [| [| k]]]]; [| | | | lia]; destruct l as [| [| [| [| l]]]]; try lia; (erewrite Godel.lev_lp_of; [| exact HA | reflexivity]); unfold ig_Tval, ig_Tx, FA, FO; cbn [rx_eval nth nacelle.at_point map]; field; repeat split; intro; nra. Qed.


Lemma ig_nec_iff (w wp K : R) : nec4 (ig_Tval w wp K) <-> ((0 <= K -> 2 * Rabs wp <= 4 * w ^ 2 - K) /\ (K < 0 -> wp ^ 2 <= 2 * w ^ 2 * (2 * w ^ 2 - K))). Proof. assert (HTQ : forall k, eta4 k = 0 -> TQ (ig_Tval w wp K) k = 2 * w ^ 2 * (k 0%nat * k 0%nat) + (2 * w ^ 2 - K) * (k 1%nat * k 1%nat + k 2%nat * k 2%nat) + 2 * wp * k 0%nat * k 2%nat). { intros k Hk. assert (E : TQ (ig_Tval w wp K) k - (2 * w ^ 2 * (k 0%nat * k 0%nat) + (2 * w ^ 2 - K) * (k 1%nat * k 1%nat + k 2%nat * k 2%nat) + 2 * wp * k 0%nat * k 2%nat) = (K - w ^ 2) * eta4 k) by (unfold TQ, sum4, ig_Tval, eta4; ring). rewrite Hk in E. lra. } split. - intros Hnec. destruct (vec4 1 0 1 0) as [kp (Ep0 & Ep1 & Ep2 & Ep3)]. assert (Hep : eta4 kp = 0) by (unfold eta4; rewrite Ep0, Ep1, Ep2, Ep3; ring). pose proof (Hnec kp Hep) as Hp. rewrite (HTQ kp Hep), Ep0, Ep1, Ep2 in Hp. destruct (vec4 1 0 (-1) 0) as [km (Em0 & Em1 & Em2 & Em3)]. assert (Hem : eta4 km = 0) by (unfold eta4; rewrite Em0, Em1, Em2, Em3; ring). pose proof (Hnec km Hem) as Hm. rewrite (HTQ km Hem), Em0, Em1, Em2 in Hm. split. + intros _. unfold Rabs. destruct (Rcase_abs wp); lra. + intros HK. set (A := 2 * w ^ 2 - K). assert (HA : 0 < A) by (unfold A; nra). assert (HwA : - A < wp /\ wp < A) by (unfold A; lra). set (s := - wp / A). assert (Hss : 0 < 1 - s * s). { replace (1 - s * s) with ((A * A - wp * wp) / (A * A)) by (unfold s; field; lra). apply Rdiv_lt_0_compat; nra. } set (q := sqrt (1 - s * s)). assert (Hq : q * q = 1 - s * s) by (unfold q; apply sqrt_sqrt; lra). destruct (vec4 1 0 s q) as [ks (Es0 & Es1 & Es2 & Es3)]. assert (Hes : eta4 ks = 0) by (unfold eta4; rewrite Es0, Es1, Es2, Es3; nra). pose proof (Hnec ks Hes) as Hs. rewrite (HTQ ks Hes), Es0, Es1, Es2 in Hs. replace (2 * w ^ 2 * (1 * 1) + (2 * w ^ 2 - K) * (0 * 0 + s * s) + 2 * wp * 1 * s) with ((2 * w ^ 2 * A - wp ^ 2) / A) in Hs by (unfold s, A; field; lra). assert (Hinv : 0 < / A) by (apply Rinv_0_lt_compat; exact HA). unfold Rdiv in Hs. assert (Hnum : 0 <= 2 * w ^ 2 * A - wp ^ 2) by (apply Rmult_le_reg_r with (/ A); [exact Hinv | rewrite Rmult_0_l; exact Hs]). unfold A in Hnum. apply Rplus_le_reg_r with (- wp ^ 2). rewrite Rplus_opp_r. exact Hnum. - intros [Hpos Hneg] k Hk. rewrite (HTQ k Hk). destruct (Rle_or_lt 0 K) as [HK | HK]. + specialize (Hpos HK). assert (Ha0 : Rabs (k 0%nat) * Rabs (k 0%nat) = k 0%nat * k 0%nat) by (unfold Rabs; destruct (Rcase_abs (k 0%nat)); ring). assert (Ha2 : Rabs (k 2%nat) * Rabs (k 2%nat) = k 2%nat * k 2%nat) by (unfold Rabs; destruct (Rcase_abs (k 2%nat)); ring). assert (Hcr : - (2 * Rabs wp * (Rabs (k 0%nat) * Rabs (k 2%nat))) <= 2 * wp * k 0%nat * k 2%nat). { replace (2 * Rabs wp * (Rabs (k 0%nat) * Rabs (k 2%nat))) with (2 * Rabs (wp * k 0%nat * k 2%nat)) by (repeat rewrite Rabs_mult; ring). pose proof (RRle_abs (- (wp * k 0%nat * k 2%nat))) as Hle. rewrite Rabs_Ropp in Hle. lra. } pose proof (Rabs_pos wp) as HRw. pose proof (Rabs_pos (k 0%nat)) as HR0. pose proof (Rabs_pos (k 2%nat)) as HR2. set (a0 := Rabs (k 0%nat)) in *. set (a2 := Rabs (k 2%nat)) in *. rewrite <- Ha0, <- Ha2. unfold eta4 in Hk. assert (H12 : k 1%nat * k 1%nat + a2 * a2 <= a0 * a0) by nra. assert (Ha20 : a2 <= a0) by nra. assert (Hmul : 2 * Rabs wp * (a0 * a2) <= (4 * w ^ 2 - K) * (a0 * a2)) by (apply Rmult_le_compat_r; [nra | exact Hpos]). destruct (Rle_or_lt 0 (2 * w ^ 2 - K)) as [HA | HA]. * rewrite Rmult_plus_distr_l. assert (Id : 2 * w ^ 2 * (a0 * a0) + (2 * w ^ 2 - K) * (a2 * a2) - (4 * w ^ 2 - K) * (a0 * a2) = 2 * w ^ 2 * (a0 - a2) ^ 2 + K * a2 * (a0 - a2)) by ring. assert (Hsq1 : 0 <= 2 * w ^ 2 * (a0 - a2) ^ 2) by (apply Rmult_le_pos; nra). assert (Hsq2 : 0 <= K * a2 * (a0 - a2)) by (apply Rmult_le_pos; [apply Rmult_le_pos; lra | lra]). assert (Hsq3 : 0 <= (2 * w ^ 2 - K) * (k 1%nat * k 1%nat)) by (apply Rmult_le_pos; [exact HA | nra]). lra. * assert (Htop : (2 * w ^ 2 - K) * (a0 * a0) <= (2 * w ^ 2 - K) * (k 1%nat * k 1%nat + a2 * a2)) by (apply Rmult_le_compat_neg_l; [lra | exact H12]). assert (H4 : 0 <= 4 * w ^ 2 - K) by lra. assert (Haa : (4 * w ^ 2 - K) * (a0 * a2) <= (4 * w ^ 2 - K) * (a0 * a0)) by (apply Rmult_le_compat_l; [exact H4 | nra]). assert (Heq : 2 * w ^ 2 * (a0 * a0) + (2 * w ^ 2 - K) * (a0 * a0) = (4 * w ^ 2 - K) * (a0 * a0)) by ring. lra. + specialize (Hneg HK). set (A := 2 * w ^ 2 - K). assert (HA : 0 < A) by (unfold A; nra). assert (Id : A * (2 * w ^ 2 * (k 0%nat * k 0%nat) + A * (k 1%nat * k 1%nat + k 2%nat * k 2%nat) + 2 * wp * k 0%nat * k 2%nat) = (A * k 2%nat + wp * k 0%nat) ^ 2 + (2 * w ^ 2 * A - wp ^ 2) * (k 0%nat * k 0%nat) + A * A * (k 1%nat * k 1%nat)) by ring. assert (Ht1 : 0 <= (A * k 2%nat + wp * k 0%nat) ^ 2) by (set (u := A * k 2%nat + wp * k 0%nat); nra). assert (Ht2 : 0 <= (2 * w ^ 2 * A - wp ^ 2) * (k 0%nat * k 0%nat)). { apply Rmult_le_pos; [| nra]. unfold A, Rminus. apply Rplus_le_reg_r with (wp ^ 2). rewrite Rplus_0_l, Rplus_assoc, Rplus_opp_l, Rplus_0_r. exact Hneg. } assert (Ht3 : 0 <= A * A * (k 1%nat * k 1%nat)) by (apply Rmult_le_pos; nra). apply Rmult_le_reg_l with A; [exact HA | rewrite Rmult_0_r; unfold A in *; lra]. Qed.


Lemma ig_gronwall_zero (Om Om1 : R -> R) (u v L r0 : R) :
  0 <= L -> u <= r0 <= v -> Om r0 = 0 ->
  (forall t, u <= t <= v -> is_derive Om t (Om1 t)) ->
  (forall t, u <= t <= v ->
    - L * Om t ^ 2 <= Om t * Om1 t /\ Om t * Om1 t <= L * Om t ^ 2) ->
  forall r, u <= r <= v -> Om r = 0.
Proof.
  intros HL Hr0 H0 HOm_der Hbd r Hr.
  destruct (Rle_or_lt r0 r) as [Hle | Hlt].
  - set (F := fun t => exp (- (2 * L) * t) * (Om t * Om t)).
    set (dF := fun t =>
      exp (- (2 * L) * t) * (2 * Om t * Om1 t - 2 * L * (Om t * Om t))).
    assert (HDF : forall t, r0 <= t <= r -> is_derive F t (dF t)). {
      intros t Ht. unfold F, dF.
      assert (H1 : derivable_pt_lim (fun z => exp (- (2 * L) * z)) t
                     (- (2 * L) * exp (- (2 * L) * t)))
        by (apply is_derive_Reals; auto_derive; [repeat split | ring]).
      assert (H2 : derivable_pt_lim Om t (Om1 t))
        by (apply is_derive_Reals, HOm_der; lra).
      apply is_derive_Reals.
      replace (exp (- (2 * L) * t) * (2 * Om t * Om1 t - 2 * L * (Om t * Om t)))
        with ((- (2 * L) * exp (- (2 * L) * t)) * (Om t * Om t)
              + exp (- (2 * L) * t) * (Om1 t * Om t + Om t * Om1 t)) by ring.
      exact (derivable_pt_lim_mult
               (fun z => exp (- (2 * L) * z))
               (fun z => Om z * Om z) t _ _ H1
               (derivable_pt_lim_mult Om Om t _ _ H2 H2)).
    }
    assert (D1p : forall s, Rmin r0 r < s < Rmax r0 r -> is_derive F s (dF s))
      by (intros s Hs; rewrite Rmin_left, Rmax_right in Hs by lra;
          apply HDF; lra).
    assert (D2p : forall s, Rmin r0 r <= s <= Rmax r0 r -> continuity_pt F s)
      by (intros s Hs; rewrite Rmin_left, Rmax_right in Hs by lra;
          apply derivable_continuous_pt; exists (dF s);
          unfold derivable_pt_abs; apply is_derive_Reals, HDF, Hs).
    destruct (MVT_gen F r0 r dF D1p D2p) as [s [Hs Hmvt]].
    cbv zeta beta in Hs, Hmvt.
    rewrite Rmin_left, Rmax_right in Hs by lra.
    unfold F, dF in Hmvt. rewrite H0 in Hmvt.
    pose proof (Hbd s ltac:(lra)) as [_ Hup].
    pose proof (exp_pos (- (2 * L) * s)) as Hes.
    pose proof (exp_pos (- (2 * L) * r)) as Her.
    assert (HdF : 2 * Om s * Om1 s - 2 * L * (Om s * Om s) <= 0)
      by (replace (2 * Om s * Om1 s - 2 * L * (Om s * Om s))
            with (2 * (Om s * Om1 s - L * Om s ^ 2)) by ring; lra).
    assert (Hle1 : exp (- (2 * L) * s)
                     * (2 * Om s * Om1 s - 2 * L * (Om s * Om s)) <= 0)
      by (rewrite <- (Rmult_0_r (exp (- (2 * L) * s)));
          apply Rmult_le_compat_l; lra).
    assert (Hle2 : exp (- (2 * L) * s)
                     * (2 * Om s * Om1 s - 2 * L * (Om s * Om s))
                     * (r - r0) <= 0)
      by (rewrite <- (Rmult_0_l (r - r0)); apply Rmult_le_compat_r; lra).
    rewrite Rmult_0_l, Rmult_0_r, Rminus_0_r in Hmvt.
    assert (HOm2 : Om r * Om r <= 0)
      by (apply Rmult_le_reg_l with (exp (- (2 * L) * r));
          [exact Her | rewrite Rmult_0_r, Hmvt; exact Hle2]).
    nra.
  - set (G := fun t => exp (2 * L * t) * (Om t * Om t)).
    set (dG := fun t =>
      exp (2 * L * t) * (2 * Om t * Om1 t + 2 * L * (Om t * Om t))).
    assert (HDG : forall t, r <= t <= r0 -> is_derive G t (dG t)). {
      intros t Ht. unfold G, dG.
      assert (H1 : derivable_pt_lim (fun z => exp (2 * L * z)) t
                     (2 * L * exp (2 * L * t)))
        by (apply is_derive_Reals; auto_derive; [repeat split | ring]).
      assert (H2 : derivable_pt_lim Om t (Om1 t))
        by (apply is_derive_Reals, HOm_der; lra).
      apply is_derive_Reals.
      replace (exp (2 * L * t) * (2 * Om t * Om1 t + 2 * L * (Om t * Om t)))
        with ((2 * L * exp (2 * L * t)) * (Om t * Om t)
              + exp (2 * L * t) * (Om1 t * Om t + Om t * Om1 t)) by ring.
      exact (derivable_pt_lim_mult
               (fun z => exp (2 * L * z))
               (fun z => Om z * Om z) t _ _ H1
               (derivable_pt_lim_mult Om Om t _ _ H2 H2)).
    }
    assert (D1p : forall s, Rmin r r0 < s < Rmax r r0 -> is_derive G s (dG s))
      by (intros s Hs; rewrite Rmin_left, Rmax_right in Hs by lra;
          apply HDG; lra).
    assert (D2p : forall s, Rmin r r0 <= s <= Rmax r r0 -> continuity_pt G s)
      by (intros s Hs; rewrite Rmin_left, Rmax_right in Hs by lra;
          apply derivable_continuous_pt; exists (dG s);
          unfold derivable_pt_abs; apply is_derive_Reals, HDG, Hs).
    destruct (MVT_gen G r r0 dG D1p D2p) as [s [Hs Hmvt]].
    cbv zeta beta in Hs, Hmvt.
    rewrite Rmin_left, Rmax_right in Hs by lra.
    unfold G, dG in Hmvt. rewrite H0 in Hmvt.
    pose proof (Hbd s ltac:(lra)) as [Hlo _].
    pose proof (exp_pos (2 * L * s)) as Hes.
    pose proof (exp_pos (2 * L * r)) as Her.
    assert (HdG : 0 <= 2 * Om s * Om1 s + 2 * L * (Om s * Om s))
      by (replace (2 * Om s * Om1 s + 2 * L * (Om s * Om s))
            with (2 * (Om s * Om1 s - (- L * Om s ^ 2))) by ring; lra).
    assert (Hge1 : 0 <= exp (2 * L * s)
                     * (2 * Om s * Om1 s + 2 * L * (Om s * Om s)))
      by (apply Rmult_le_pos; lra).
    assert (Hge2 : 0 <= exp (2 * L * s)
                     * (2 * Om s * Om1 s + 2 * L * (Om s * Om s))
                     * (r0 - r))
      by (apply Rmult_le_pos; lra).
    rewrite Rmult_0_l, Rmult_0_r, Rminus_0_l in Hmvt.
    assert (HOm2 : Om r * Om r <= 0)
      by (apply Rmult_le_reg_l with (exp (2 * L * r));
          [exact Her | rewrite Rmult_0_r; lra]).
    nra.
Qed.




Theorem ig_frame_orthonormal (H D : R -> R) (x : nat -> R) (k l : nat) :
  0 < D (x 1%nat) -> (k < 4)%nat -> (l < 4)%nat ->
  bil (ig_g H D x) (ig_efr H D x k) (ig_efr H D x l) =
    if Nat.eqb k l then (if Nat.eqb k 0 then -1 else 1) else 0.
Proof.
  intros HD Hk Hl. unfold bil, sum4, ig_g, ig_efr.
  destruct k as [| [| [| [| k]]]]; [| | | | lia];
  destruct l as [| [| [| [| l]]]]; try lia;
  cbn [Nat.eqb]; field; lra.
Qed.

Theorem ig_nec_vorticity_zero (H H1 H2 D D1 D2 : R -> R) (a b r0 : R) :
  (forall r, a < r < b -> 0 < D r) ->
  (forall r, a < r < b ->
    is_derive H r (H1 r) /\ is_derive H1 r (H2 r) /\
    is_derive D r (D1 r) /\ is_derive D1 r (D2 r)) ->
  (forall r, a < r < b -> continuity_pt D2 r) ->
  (forall x, a < x 1%nat < b -> nec4 (ig_Gfr H D x)) ->
  a < r0 < b -> H1 r0 = 0 ->
  forall r, a < r < b -> H1 r = 0 /\ H r = H r0 /\ D2 r <= 0.
Proof.
  intros HD Hder HcD2 Hnec Hr0 HH10.
  set (Om := fun t => H1 t / (2 * D t)).
  set (Om1 := fun t => (H2 t * D t - H1 t * D1 t) / (2 * D t ^ 2)).
  set (K := fun t => D2 t / D t).
  assert (Hnec_pt : forall t, a < t < b -> nec4 (ig_Tval (Om t) (Om1 t) (K t))). {
    intros t Ht.
    pose (xt := fun i : nat => if Nat.eqb i 1 then t else 0).
    assert (Hxt : a < xt 1%nat < b) by (unfold xt; cbn [Nat.eqb]; exact Ht).
    assert (Heq : forall k l, (k < 4)%nat -> (l < 4)%nat ->
      ig_Gfr H D xt k l = ig_Tval (Om t) (Om1 t) (K t) k l). {
      intros k l Hk Hl.
      rewrite (ig_Gfr_eq H H1 H2 D D1 D2 a b xt k l HD Hder Hxt Hk Hl).
      reflexivity.
    }
    exact (proj1 (nec4_ext _ _ Heq) (Hnec xt Hxt)).
  }
  assert (HOm_der : forall t, a < t < b -> is_derive Om t (Om1 t)). {
    intros t Ht.
    destruct (Hder t Ht) as (_ & HH2 & HD1 & _).
    pose proof (HD t Ht) as HDt.
    apply is_derive_Reals. unfold Om, Om1.
    replace ((H2 t * D t - H1 t * D1 t) / (2 * D t ^ 2))
      with ((H2 t * (2 * D t) - (2 * D1 t) * H1 t) / Rsqr (2 * D t))
      by (unfold Rsqr; field; lra).
    exact (derivable_pt_lim_div H1 (fun z => 2 * D z) t (H2 t) (2 * D1 t)
             (proj1 (is_derive_Reals H1 t (H2 t)) HH2)
             (derivable_pt_lim_scal D 2 t (D1 t)
                (proj1 (is_derive_Reals D t (D1 t)) HD1))
             ltac:(lra)).
  }
  assert (HOm_zero : forall r, a < r < b -> Om r = 0). {
    intros r Hr.
    set (u := Rmin r0 r). set (v := Rmax r0 r).
    assert (Huv : u <= v)
      by (unfold u, v; apply Rle_trans with r0; [apply Rmin_l | apply Rmax_l]).
    assert (Hub : forall t, u <= t <= v -> a < t < b)
      by (intros t Ht; unfold u, v, Rmin, Rmax in Ht; destruct (Rle_dec r0 r); lra).
    assert (HcOm : forall t, u <= t <= v -> continuity_pt Om t). {
      intros t Ht. apply derivable_continuous_pt.
      exists (Om1 t). unfold derivable_pt_abs.
      apply is_derive_Reals, HOm_der, Hub, Ht.
    }
    assert (HcOm2 : forall t, u <= t <= v -> continuity_pt (fun z => Om z * Om z) t). {
      intros t Ht. exact (continuity_pt_mult Om Om t (HcOm t Ht) (HcOm t Ht)).
    }
    assert (HcNK : forall t, u <= t <= v -> continuity_pt (fun z => - K z) t). {
      intros t Ht. pose proof (Hub t Ht) as Hab.
      destruct (Hder t Hab) as (_ & _ & HD1 & _).
      pose proof (HD t Hab) as HDt.
      assert (HcD : continuity_pt D t)
        by (apply derivable_continuous_pt; exists (D1 t);
            unfold derivable_pt_abs; apply is_derive_Reals; exact HD1).
      exact (continuity_pt_opp K t
               (continuity_pt_div D2 D t (HcD2 t Hab) HcD ltac:(lra))).
    }
    destruct (continuity_ab_maj (fun z => Om z * Om z) u v Huv HcOm2)
      as [c1 [HM1 Hc1]].
    destruct (continuity_ab_maj (fun z => - K z) u v Huv HcNK)
      as [c2 [HM2 Hc2]].
    set (M1 := Om c1 * Om c1).
    set (M2 := Rmax 0 (- K c2)).
    set (L := 1 + 4 * M1 + 2 * M2).
    assert (HM10 : 0 <= M1) by (unfold M1; nra).
    assert (HM20 : 0 <= M2) by (unfold M2; apply Rmax_l).
    assert (HL1 : 1 <= L) by (unfold L; lra).
    assert (HLL : L <= L ^ 2) by nra.
    assert (Hbd : forall t, u <= t <= v ->
      - L * Om t ^ 2 <= Om t * Om1 t /\ Om t * Om1 t <= L * Om t ^ 2). {
      intros t Ht.
      pose proof (HM1 t Ht) as HOm_le. fold M1 in HOm_le.
      assert (HOm_sq : Om t ^ 2 <= M1)
        by (replace (Om t ^ 2) with (Om t * Om t) by ring; exact HOm_le).
      pose proof (HM2 t Ht) as HNK_le.
      assert (HNK_M2 : - K t <= M2)
        by (unfold M2; apply Rle_trans with (- K c2); [exact HNK_le | apply Rmax_r]).
      pose proof (proj1 (ig_nec_iff (Om t) (Om1 t) (K t)) (Hnec_pt t (Hub t Ht)))
        as [Hpos Hneg].
      assert (Hsq : Om1 t ^ 2 <= L ^ 2 * Om t ^ 2). {
        destruct (Rle_or_lt 0 (K t)) as [HK | HK].
        - specialize (Hpos HK).
          assert (Ha : - (2 * Om t ^ 2) <= Om1 t /\ Om1 t <= 2 * Om t ^ 2)
            by (unfold Rabs in Hpos; destruct (Rcase_abs (Om1 t)); lra).
          assert (Hb1 : Om1 t ^ 2 <= 4 * Om t ^ 2 * Om t ^ 2). {
            replace (4 * Om t ^ 2 * Om t ^ 2) with ((2 * Om t ^ 2) ^ 2) by ring.
            set (w2 := 2 * Om t ^ 2) in *. nra.
          }
          assert (Hb2a : 4 * Om t ^ 2 <= L) by (unfold L; lra).
          assert (Hb2 : 4 * Om t ^ 2 <= L ^ 2) by lra.
          assert (Hb3 : 4 * Om t ^ 2 * Om t ^ 2 <= L ^ 2 * Om t ^ 2)
            by (apply Rmult_le_compat_r; [nra | exact Hb2]).
          eapply Rle_trans; [exact Hb1 | exact Hb3].
        - specialize (Hneg HK).
          assert (Hb1a : 2 * (2 * Om t ^ 2 - K t) <= L) by (unfold L; lra).
          assert (Hb1 : 2 * (2 * Om t ^ 2 - K t) <= L ^ 2) by lra.
          assert (Hb2 : 2 * Om t ^ 2 * (2 * Om t ^ 2 - K t) <= L ^ 2 * Om t ^ 2). {
            replace (2 * Om t ^ 2 * (2 * Om t ^ 2 - K t))
              with (2 * (2 * Om t ^ 2 - K t) * Om t ^ 2) by ring.
            apply Rmult_le_compat_r; [nra | exact Hb1].
          }
          eapply Rle_trans; [exact Hneg | exact Hb2].
      }
      assert (Hmul : (Om t * Om1 t) ^ 2 <= (L * Om t ^ 2) ^ 2). {
        replace ((Om t * Om1 t) ^ 2) with (Om t ^ 2 * Om1 t ^ 2) by ring.
        replace ((L * Om t ^ 2) ^ 2) with (Om t ^ 2 * (L ^ 2 * Om t ^ 2)) by ring.
        apply Rmult_le_compat_l; [nra | exact Hsq].
      }
      assert (HLOm : 0 <= L * Om t ^ 2) by (apply Rmult_le_pos; nra).
      replace (- L * Om t ^ 2) with (- (L * Om t ^ 2)) by ring.
      set (X := Om t * Om1 t) in *. set (Y := L * Om t ^ 2) in *.
      nra.
    }
    apply (ig_gronwall_zero Om Om1 u v L r0);
      [lra
      | unfold u, v; split; [apply Rmin_l | apply Rmax_l]
      | unfold Om; rewrite HH10; field; pose proof (HD r0 Hr0); lra
      | intros t Ht; apply HOm_der, Hub, Ht
      | exact Hbd
      | unfold u, v; split; [apply Rmin_r | apply Rmax_r]].
  }
  assert (HH1_zero : forall r, a < r < b -> H1 r = 0). {
    intros r Hr. pose proof (HOm_zero r Hr) as HO.
    unfold Om in HO. pose proof (HD r Hr) as HDr.
    apply Rmult_eq_reg_r with (/ (2 * D r));
      [rewrite Rmult_0_l; exact HO | apply Rinv_neq_0_compat; lra].
  }
  intros r Hr. split; [exact (HH1_zero r Hr) | split].
  - assert (D1p : forall s, Rmin r0 r < s < Rmax r0 r -> is_derive H s (H1 s)). {
      intros s Hs. unfold Rmin, Rmax in Hs. destruct (Rle_dec r0 r);
      exact (proj1 (Hder s ltac:(lra))).
    }
    assert (D2p : forall s, Rmin r0 r <= s <= Rmax r0 r -> continuity_pt H s). {
      intros s Hs. unfold Rmin, Rmax in Hs.
      apply derivable_continuous_pt. exists (H1 s).
      unfold derivable_pt_abs. apply is_derive_Reals.
      destruct (Rle_dec r0 r); exact (proj1 (Hder s ltac:(lra))).
    }
    destruct (MVT_gen H r0 r H1 D1p D2p) as [s [Hs Hmvt]].
    cbv zeta beta in Hs, Hmvt.
    unfold Rmin, Rmax in Hs.
    assert (Hsab : a < s < b) by (destruct (Rle_dec r0 r); lra).
    rewrite (HH1_zero s Hsab) in Hmvt. lra.
  - pose proof (proj1 (ig_nec_iff (Om r) (Om1 r) (K r)) (Hnec_pt r Hr)) as [Hpos _].
    rewrite (HOm_zero r Hr) in Hpos.
    pose proof (Rabs_pos (Om1 r)) as HRa.
    assert (HKle : K r <= 0). {
      destruct (Rle_or_lt 0 (K r)) as [HK | HK]; [specialize (Hpos HK); lra | lra].
    }
    unfold K in HKle. pose proof (HD r Hr) as HDr.
    replace (D2 r) with (D r * (D2 r / D r)) by (field; lra).
    rewrite <- (Rmult_0_r (D r)). apply Rmult_le_compat_l; lra.
Qed.

Corollary ig_nec_no_localized_rotation (H H1 H2 D D1 D2 : R -> R) (a b r0 r1 : R) :
  (forall r, a < r < b -> 0 < D r) ->
  (forall r, a < r < b ->
    is_derive H r (H1 r) /\ is_derive H1 r (H2 r) /\
    is_derive D r (D1 r) /\ is_derive D1 r (D2 r)) ->
  (forall r, a < r < b -> continuity_pt D2 r) ->
  a < r0 < b -> a < r1 < b -> H1 r0 = 0 -> H1 r1 <> 0 ->
  ~ (forall x, a < x 1%nat < b -> nec4 (ig_Gfr H D x)).
Proof.
  intros HD Hder HcD2 Hr0 Hr1 H0 H1nz Hnec.
  destruct (ig_nec_vorticity_zero H H1 H2 D D1 D2 a b r0 HD Hder HcD2 Hnec Hr0 H0 r1 Hr1)
    as [H1z _].
  exact (H1nz H1z).
Qed.

Corollary ig_nec_static_no_closed_causal (H H1 H2 D D1 D2 : R -> R) (a b r0 : R)
    (c dc : R -> nat -> R) :
  (forall r, a < r < b -> 0 < D r) ->
  (forall r, a < r < b ->
    is_derive H r (H1 r) /\ is_derive H1 r (H2 r) /\
    is_derive D r (D1 r) /\ is_derive D1 r (D2 r)) ->
  (forall r, a < r < b -> continuity_pt D2 r) ->
  (forall x, a < x 1%nat < b -> nec4 (ig_Gfr H D x)) ->
  a < r0 < b -> H r0 = 0 -> H1 r0 = 0 ->
  (forall s, 0 <= s <= 1 -> a < c s 1%nat < b) ->
  (forall s, 0 <= s <= 1 -> is_derive (fun u => c u 0%nat) s (dc s 0%nat)) ->
  (forall s, 0 <= s <= 1 -> bil (ig_g H D (c s)) (dc s) (dc s) <= 0) ->
  (forall s, 0 <= s <= 1 ->
    dc s 0%nat <> 0 \/ dc s 1%nat <> 0 \/ dc s 2%nat <> 0 \/ dc s 3%nat <> 0) ->
  c 1 0%nat <> c 0 0%nat.
Proof.
  intros HD Hder HcD2 Hnec Hr0 HH0 HH10 Hdom Hcd Hcaus Hnz E.
  assert (D1p : forall s, Rmin 0 1 < s < Rmax 0 1 ->
    is_derive (fun u => c u 0%nat) s (dc s 0%nat))
    by (intros s Hs; rewrite Rmin_left, Rmax_right in Hs by lra; apply Hcd; lra).
  assert (D2p : forall s, Rmin 0 1 <= s <= Rmax 0 1 ->
    continuity_pt (fun u => c u 0%nat) s)
    by (intros s Hs; rewrite Rmin_left, Rmax_right in Hs by lra;
        apply derivable_continuous_pt; exists (dc s 0%nat);
        unfold derivable_pt_abs; apply is_derive_Reals, Hcd, Hs).
  destruct (MVT_gen (fun u => c u 0%nat) 0 1 (fun s => dc s 0%nat) D1p D2p)
    as [s [Hs Hmvt]].
  cbv zeta beta in Hs, Hmvt. rewrite Rmin_left, Rmax_right in Hs by lra.
  rewrite E in Hmvt.
  assert (Hdc0 : dc s 0%nat = 0) by lra.
  pose proof (Hdom s Hs) as Hcs.
  destruct (ig_nec_vorticity_zero H H1 H2 D D1 D2 a b r0 HD Hder HcD2 Hnec Hr0 HH10
              (c s 1%nat) Hcs) as (_ & HHs & _).
  rewrite HH0 in HHs.
  pose proof (HD _ Hcs) as HDs.
  pose proof (Hcaus s Hs) as Hle.
  unfold bil, sum4, ig_g in Hle. rewrite Hdc0, HHs in Hle.
  assert (Hsum : dc s 1%nat * dc s 1%nat
                 + D (c s 1%nat) ^ 2 * (dc s 2%nat * dc s 2%nat)
                 + dc s 3%nat * dc s 3%nat <= 0) by lra.
  assert (H1sq : 0 <= dc s 1%nat * dc s 1%nat) by nra.
  assert (H2sq : 0 <= D (c s 1%nat) ^ 2 * (dc s 2%nat * dc s 2%nat))
    by (apply Rmult_le_pos; nra).
  assert (H3sq : 0 <= dc s 3%nat * dc s 3%nat) by nra.
  destruct (Hnz s Hs) as [Hz0 | [Hz1 | [Hz2 | Hz3]]].
  - contradiction.
  - assert (Hpos : 0 < dc s 1%nat * dc s 1%nat) by nra. lra.
  - assert (Hpos : 0 < D (c s 1%nat) ^ 2 * (dc s 2%nat * dc s 2%nat))
      by (apply Rmult_lt_0_compat; nra). lra.
  - assert (Hpos : 0 < dc s 3%nat * dc s 3%nat) by nra. lra.
Qed.
