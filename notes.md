`weight_decay_adaptation_geometry.ipynb`:

- WD changes the distribution of parameter magnitudes on different layers of model.
- Parameter magnitude influences effective LR.
- Adjusting the global fine-tuning LR appears insufficient to eliminate the reported plasticity advantage.

Central question: Does norm distribution (calc using **Frobenius norm**) from pretraining change the direction and usefulness of subsequent learning, rather than merely its speed?

| Section | Purpose                          | Main Question                                                            |
| ------- | -------------------------------- | ------------------------------------------------------------------------ |
| 0a      | Checkpoint and setup             |                                                                          |
| 0b      | Native adaptation anchor         | Does the original plasticity phenomenon occur under our protocol?        |
| I       | Static parameter geometry        | How does WD distribute parameter magnitudes?                             |
| II      | Historical norm dynamics         | How does WD influence the accumulation of historical updates?            |
| III     | Published LR coverage audit      | Was the original LR sweep sufficient to compensate for norm differences? |
| IV      | Function-preserving intervention | Can we transfer norms without substantially changing the function?       |
| V       | Inherited optimizer dynamics     | Does norm rescaling change optimization as mathematically predicted?     |
| VI      | Fisher functional geometry       | Does norm rescaling change the direction of function adaptation?         |
| VII     | Hierarchical compensation        | How fine-grained must LR adjustment be to reproduce that direction?      |
| VIII    | Adaptation and retention         | Is the new direction actually more useful?                               |
| IX      | Short training trajectories      | Do the local effects persist over multiple optimization steps?           |
| X       | Evidence synthesis               | Which hypotheses are supported by the results?                           |

$$\underbrace{W_l^L = r_l^L U_l^L}_{\text{Original}} \longrightarrow \underbrace{\widetilde{W}_l^L = r_l^H U_l^L}_{\text{Transplanted}}$$

| Pretraining WD | Hugging Face checkpoint | Role                 |
| -------------: | :---------------------- | :------------------- |
|            0.0 | `OLMo-2-1B-1x-WD0`      | Static analysis      |
|            0.1 | `OLMo-2-1B-1x`          | Primary — Low (L)    |
|            0.3 | `OLMo-2-1B-1x-WD03`     | Static analysis      |
|            0.6 | `OLMo-2-1B-1x-WD06`     | Primary — Medium (M) |
|            1.0 | `OLMo-2-1B-1x-WD1`      | Primary — High (H)   |

Q, K, V, O, Up and Down Projection

Datasets: {SimpleScaling full59K, RACE, WikiText-103, GSM8K}. First 2 links downstream learning tasks $\rightarrow$ determine whether the geometry produces consistent effects across different kinds of learning. WikiText for testing the tradeoff between adaptation and core skills.

| Partition   | Purpose                                                   |
| :---------- | :-------------------------------------------------------- |
| `train`     | Actually optimize the parameters                          |
| `cal`       | Select learning rates and experimental coefficients       |
| `eval`      | Independently evaluate the final results                  |
| `grad_cal`  | Calculate diagnostic gradients during calibration         |
| `grad_eval` | Calculate independent diagnostic gradients for evaluation |

# Section 0b

$L_s(t)$ represent the downstream evaluation loss of checkpoint s after t optimization steps.
Adaptation as: $P_s(t) = L_s(0) - L_s(t)$
$\boxed{\Delta(t) = P_H(t) - P_s(t)}$

## Relevance gate

Use the result from calibration and downstream performance to determine how we should interpret the later experiments

| Anchor result                       | Implication                                                                                                  |
| :---------------------------------- | :----------------------------------------------------------------------------------------------------------- |
| High WD adapts better               | We have a local phenomenon to explain.                                                                       |
| Models are approximately equivalent | Geometry may influence learning, but it is not established as an explanation of a plasticity advantage here. |
| Low WD adapts better                | Our mechanism must account for the reversed phenomenon.                                                      |
| Inconclusive                        | More data, seeds, or training may be required.                                                               |

# Section I — parameter check-up

freeze the checkpoint, and see the parameter matrices
For every matrix $W_i$, it calculates:
**Frobenius norm**: $r_i = \|W_i\|_F = \sqrt{\sum_{j,k} W_{i,jk}^2}$

**RMS**: $RMS(W_i) = \frac{\|W_i\|_F}{\sqrt{N_i}}$
where $N_i$ is the number of parameters in the matrix.

**Squared-norm share**: $p_i = \frac{r_i^2}{\sum_j r_j^2}$ measures relative distribution of squared parameters magnitude throughout the network.

## Setting up the transfer of norm profile

For parameter block i, recipient s and donor h,
$$r_i^s = \|W_i^s\|_F, \qquad r_i^h = \|W_i^h\|_F.$$
Define $c_i = \frac{r_i^h}{r_i^s}$ as the scaling factor to make the recipient's magnitude = to donor's.

About the effective lr, recall the derivation: $\eta_\text{eff} = \frac{\eta}{r}$
Effective angular lr describes how strongly the numerical lr is translated into movement in normalized parameter space.

# Section II — Historical norm dynamics

explains the observed parameter magnitudes formed during pretraining.

AdamW: $W_{t+1} = c_t W_t - \eta_t A_t \qquad c_t = 1 - \eta_t \lambda \qquad q_t = \|W_t\|_F^2$.

$$
\begin{aligned}
q_{t+1} &= c_t^2 q_t + \eta_t^2 \|A_t\|_F^2 - 2\eta_t c_t \langle W_t, A_t \rangle_F. \end{aligned}
$$

| Term                   | Meaning                                                  |
| :--------------------- | :------------------------------------------------------- |
| $c_t^2 q_t$            | Remaining magnitude after decay                          |
| $\eta_t^2 \|A_t\|_F^2$ | Magnitude introduced by adaptive updates                 |
| Cross term             | Interaction between current weights and update direction |

Limitation is that we don't have the whole history of optimization and each update step's parameter space traces.

# Section III — Published lr coverage audit

compensating between scaling param magnitudes and increasing LR.
Global compensation:
From Section I, we obtain the individual factos:
$$a_1, a_2, \ldots, a_m$$
Geometric mean as global amplifier:

$$\boxed{a_{\text{global}} = \exp\left(\frac{1}{m}\sum_{i=1}^m \log a_i\right)}$$

reciprocal means "nghịch đảo"
Geoemtric mean is the arithmetic mean in logarithm space.

Since we are dealing with scaling factors, we measure the error in lograithm space:
$$\min_{a > 0} \sum_{l=1}^m \left(\log \frac{a}{a_l}\right)^2.$$

# Section IV — Function-preserving invervention validation

Checking to see if norm changes connecting to model's existing function.

1. Normalization
   Connsider RMSNorm:
   $$N(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\|x\|^2 + \epsilon}}.$$
   Scale by positive c:
   $$N(cx) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\|x\|^2 + \frac{\epsilon}{c^2}}}.$$
   But changing the magnitude changes $\eta_\text{eff}$, so if still representing the same function, we will know whether altering radial geometry alone can alter subsequent optimization interactions.

   This property motivates the selection of Q, K, V, O, up and down projections.

   **Gate projection is excluded**: OLM uses SwiGLU:
   $$f(x) = W_{\text{down}} \left[\text{SiLU}(W_{\text{gate}}x) \odot (W_{\text{up}}x)\right].$$
   Rescaling the $\text{up}_\text{prj}$ produces an overall scaling of its contribution. But scale the gate projection gives $SiLU(cW_\text{gate}x)$, but $SiLU(cz) \neq cSiLU(z)$. Therefore, changing the gate magnitude can change the actual nonlinear computation rather than merely its scale.

## How to verify func firm?

Use the SimpleScaling that have math Qs.

original model logits: $z_0 = f_\theta(X)$.
and norm-transplanted logits: $z_1 = f_{\tilde{\theta}}(X).$
Prediction distributions:
$$p_0 = softmax(z_0)$$
$$p_1 = softmax(z_1)$$

Calc KL divergence:
$$\boxed{D_{\text{KL}}(p_0 \| p_1) = \sum_j p_{0,j} \log \frac{p_{0,j}}{p_{1,j}}}$$

If the model produce identical p, KL is 0. Also measures logit differences, residual-stream differences and cross-entropy changes. Help determines where numerical differences accumulate inside the network.
Residual stream is the hidden representation passed between transformer layers.

- Radial geometry: Parameter magnitudes
- Directional geometry: normalized param directions
- Normalized spectral geometry: relative transformation strengths
- Optimization geometry: how params and functions respond to optimization.

**Gate projection** is a learnable weight matrix inside a Transformer's ffn (MLP) that controls how strongly different intermediate features contribute to the output.

# Section V — Inherited optimizer dynamics

scaling and optimizing gradients.

For a scale-invariant parameter block, parameter w, loss:
$$L(cw) = L(w)$$
Differentiating this relationship gives:
$$\boxed{g(cw) = \frac{1}{c}g(w)}$$
where
$$g(w) = \nabla_w L(w)$$

g is gradients

## angular_stats() calc

let $u = \frac{w}{r}$

The signed radial component is
$$\alpha = u^\top \Delta w$$
Tangential magnitude:
$$\beta=\|(I-uu^\top)\Delta w\|$$

## Exact versus first-order angular displacement

We have:
$$\Delta\phi \approx \frac{\|\Delta w_\perp\|}{r}.$$
Actual angle:
$$\boxed{\Delta\phi = \operatorname{atan2}(\beta, r + \alpha)}$$

It then compares the predicted angular amplification $\frac{1}{c}$ against the actual observed amplification.

# Section V.2 — Physical transplant and optimizer emulation

whether actively changing param magnitudes is equivalent to changing the corresponding optimizer configs.

<div style="border: 1px solid rgba(128, 128, 128, 0.3); border-radius: 14px; padding: 20px; font-family: sans-serif;">

  <!-- Comparison 1 -->
  <div>
    <div style="font-weight: 600; margin-bottom: 14px; font-size: 15px;">
      Comparison 1 — Can we reproduce the transplant?
    </div>
    <div style="display: flex; gap: 12px;">
      <div style="flex: 1; border: 1px solid rgba(128, 128, 128, 0.3); border-radius: 10px; padding: 18px 12px; text-align: center;">
        <div style="font-weight: 600; margin-bottom: 16px;">Physical</div>
        <div style="margin: 16px 0; font-size: 16px;">$w' = cw$</div>
        <div style="opacity: 0.75; font-size: 13px;">Original optimizer</div>
      </div>
      <div style="flex: 1; border: 1px solid rgba(128, 128, 128, 0.3); border-radius: 10px; padding: 18px 12px; text-align: center;">
        <div style="font-weight: 600; margin-bottom: 16px;">Exact emulation</div>
        <div style="margin: 16px 0; font-size: 16px;">$w' = w$</div>
        <div style="opacity: 0.75; font-size: 13px;">Adjusted optimizer</div>
      </div>
    </div>
    <div style="text-align: center; opacity: 0.85; font-size: 13px; margin-top: 14px;">
      Expected: equivalent trajectories under exact assumptions.
    </div>
  </div>

  <!-- Horizontal Divider -->
  <hr style="border: none; border-top: 1px solid rgba(128, 128, 128, 0.25); margin: 20px 0;" />

  <!-- Comparison 2 -->
  <div>
    <div style="font-weight: 600; margin-bottom: 14px; font-size: 15px;">
      Comparison 2 — Can we undo the transplant's effect?
    </div>
    <div style="display: flex; gap: 12px;">
      <div style="flex: 1; border: 1px solid rgba(128, 128, 128, 0.3); border-radius: 10px; padding: 18px 12px; text-align: center;">
        <div style="font-weight: 600; margin-bottom: 16px;">Baseline</div>
        <div style="margin: 16px 0; font-size: 16px;">$w' = w$</div>
        <div style="opacity: 0.75; font-size: 13px;">Original optimizer</div>
      </div>
      <div style="flex: 1; border: 1px solid rgba(128, 128, 128, 0.3); border-radius: 10px; padding: 18px 12px; text-align: center;">
        <div style="font-weight: 600; margin-bottom: 16px;">Compensated</div>
        <div style="margin: 16px 0; font-size: 16px;">$w' = cw$</div>
        <div style="opacity: 0.75; font-size: 13px;">Inverse compensation</div>
      </div>
    </div>
    <div style="text-align: center; opacity: 0.85; font-size: 13px; margin-top: 14px;">
      Expected: the original learning behavior is restored.
    </div>
  </div>

  <!-- Horizontal Divider -->
  <hr style="border: none; border-top: 1px solid rgba(128, 128, 128, 0.25); margin: 20px 0;" />

  <!-- Comparison 3 -->
  <div>
    <div style="font-weight: 600; margin-bottom: 14px; font-size: 15px;">
      Comparison 3 — Is LR adjustment alone sufficient?
    </div>
    <div style="display: flex; gap: 12px;">
      <div style="flex: 1; border: 1px solid rgba(128, 128, 128, 0.3); border-radius: 10px; padding: 18px 12px; text-align: center;">
        <div style="font-weight: 600; margin-bottom: 16px;">Physical</div>
        <div style="margin: 16px 0; font-size: 16px;">$w' = cw$</div>
        <div style="opacity: 0.75; font-size: 13px;">Original optimizer</div>
      </div>
      <div style="flex: 1; border: 1px solid rgba(128, 128, 128, 0.3); border-radius: 10px; padding: 18px 12px; text-align: center;">
        <div style="font-weight: 600; margin-bottom: 16px;">LR-only</div>
        <div style="margin: 16px 0; font-size: 16px;">$w' = w$</div>
        <div style="opacity: 0.75; font-size: 13px;">Adjusted LR only</div>
      </div>
    </div>
    <div style="text-align: center; opacity: 0.85; font-size: 13px; margin-top: 14px;">
      Expected: approximate agreement when additional optimizer effects are negligible.
    </div>
  </div>

</div>
