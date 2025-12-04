# Schedule
1. Introduction, Brownian motion and Itô's calculus, basic concepts of SDE
2. Fokker-Planck equation, diffusion processes, convergence of diffusion process, coupling and mixing time
3. Functional inequalities and diffusion process convergence
4. Discretization of diffusion process, application to MCMC and stochastic optimization
5. Advanced topics in discretization and sampling, Score-based diffusion generative models
6. Denoising diffusion generative models, discretization and learning of diffusion models
7. RL basics, value functions and value learning
8. Continuous-time control problem, HJB equations, continuous-time RL
9. Advanced topics in continuous-time RL, applications to diffusion model fine-tuning

# Lecture 1. Introduction, Brownian motion and Itô's calculus, basic concepts of SDE

## Brownian Motion
**Motivation**: simple random walk
For a discrete-time stochastic process $X_{n+1}= X_{n} + Z_{n+1}$, where $X_{0}=0$ and $Z_n =\begin{cases}1, & \text{w.p. } \frac{1}{2} \\-1, & \text{w.p. } \frac{1}{2}\end{cases}$
Consider $X_{nt}$. By CLT, for fixed $t > 0$, $\frac{1}{\sqrt{n}}X_{\lfloor nt \rfloor} \xrightarrow{d} \mathcal{N}(0, t)$
Hope: $\left(\frac{1}{\sqrt{n}} X_{\lfloor nt \rfloor}: 0 \le t \le T\right) \xrightarrow{d} \text{Something}$
Let $\left(B_{t}: t\ge 0\right)$ be the limit. Equivalently, we can define BM as a Gaussian Process.
- For any $t_{1}$, $t_{2}$, $\cdots$, $t_{n}$, $B(t_{1})$, $B(t_{2})$, $\cdots$, $B(t_{n})$ is a Gaussian r.v.
- Independent increment: $(B(t)-B(s))\perp B(s)$ for $t \gt s$.
- $\mathbb{E}\left[B_{t}B_{s}\right]=min(t, s)$.
- Regularity: w.p.1, $\left(B_{t}: t \ge 0\right)$ is a continuous function. 
	- Everywhere continuous, nowhere differentiable.
	- Graph has fractal dimension 1.5
- BM is a martingale(鞅).
	- Definition of martingale: $\mathbb{E}\left[B_{t} \mid \left(B_{r}:0\le r \le s \right)\right] = B_{s}$
	- Important theorem of martingale: **Optimal stopping theorem**
		- ($T$ is stopping time, satisfying $\left|B_{T}\right|\le C \lt +\infty$), then $\mathbb{E}\left[B_{T}\right]= \mathbb{E}\left[B_0\right]=0$
It can be shown that processes satisfying these 5 properties.

## Itô's Calculus

>[!problem]
>Can we make sense of $\int^{t}_{0} Y_{s} \mathrm{d}B_{s}$ (for some adapted stochastic process $Y$), where $Y_{t}\in \mathcal{F}_t$
>- $\mathcal{F}_{t}$ is filtration (Information about $B$ within time $\left[0, t\right]$)

Recall Riemann-Stieltjes integral. 
Let $h \in \mathbb{C}^{1}$, $\int^{t}_{0}f(s) \mathrm{d}h(s) := \lim\limits_{n\to +\infty} \sum\limits_{i=0}^{n} f(\xi_{i}) \left(h(s_{i+1}) - h(s_{i})\right)$
For BM, the limit of the sum depends on how we choose $\xi_{i} \in \left[s_{i}, s_{i+1}\right]$
**e.g.** For $\int^{1}_{0}B_{t}\mathrm{d}B_{t}$
- By selecting left end-point: $I_{l}(n) = \sum\limits_{i=0}^{n-1} B(s_{i})\left(B(s_{i+1})-B(s_{i})\right)$
- By selecting right end-point: $I_{r}(n) = \sum\limits_{i=0}^{n-1} B(s_{i+1})\left(B(s_{i+1})-B(s_{i})\right)$
$I_{r}(n) - I_{l}(n) = \sum\limits_{i=0}^{n-1}\left(B(s_{i+1})-B(s_{i})\right)^{2}$. Each term is square of $\mathcal{N}(0, s_{i+1}-s_{i})$, so $\mathbb{E}\left[I_{r}(n)\right]-\mathbb{E}\left[I_{l}(n)\right] = \sum\limits_{i=0}^{n-1}(s_{i+1}-s_{i})=1$
In fact, we can compute:
- $I_{l}(n) \rightarrow \frac{1}{2}(B_{1}^{2}-1)$
- $I_{r}(n) \rightarrow \frac{1}{2}(B_{1}^{2}+1)$

>[!definition]
>**Itô's calculus**. Always take left end-point to calculate the limit.
>Itô's calculus define $\int^{t}_{0}Y_{s}\mathrm{d}B_{s}$ as the limit of $\sum\limits_{i=0}^{n-1}Y_{t_{i}} (B_{t_{i+1}} - B_{t_{i}})$ ($\mathbb{L}^{2}$ convergence)
>- $\sum\limits_{i=0}^{n-1}Y_{t_{i}} (B_{t_{i+1}} - B_{t_{i}})$ is Cauchy in $\mathbb{L}^{2}$ metric

### Itô's formula
>[!problem]
>Is there analogue of Newton-Leibniz for Itô's calculus?
>- For Stratonovich integral. ✅
>- For Itô integral. Need correction

**e.g.** $\int^{1}_{0}B_{t}\mathrm{d}B_{t} \neq \frac{1}{2}B_{1}^{2} - \frac{1}{2}B_{0}^{2}$
Derivation: for $f \in \mathbb{C}^{2}$, $f(B_{t})-f(B_{0})=\sum\limits_{i=0}^{n-1} (f(B_{t_{i+1}})-f(B_{t_{i}}))$
Taylor expansion: $$f(B_{t_{i+1}})-f(B_{t_{i}}) = (B_{t_{i+1}}-B_{t_{i}})f^{\prime}(B_{t_{i}}) + \frac{1}{2}(B_{t_{i+1}}-B_{t_{i}})^{2} f^{\prime\prime}(B_{t_{i}}) + o(\left|B_{t_{i+1}}-B_{t_{i}}\right|^2)$$
Then, $$f(B_{t})-f(B_{0})= 
\sum\limits_{i=0}^{n-1} (B_{t_{i+1}}-B_{t_{i}})f^{\prime}(B_{t_{i}}) + 
\frac{1}{2} \sum\limits_{i=0}^{n-1} (B_{t_{i+1}}-B_{t_{i}})^{2} f^{\prime\prime}(B_{t_{i}}) + 
o(\sum\limits_{i=0}^{n-1} \left|B_{t_{i+1}}-B_{t_{i}}\right|^2)$$
- Term 1: $\int^{t}_{0}f^{\prime}(B_{s})\mathrm{d}B_{s}$.
- Term 2: $\mathbb{E}\left[ (B_{t_{i+1}}-B_{t_{i}})^{2} \right] = t_{i+1} - t_{i}$, so $\sum\limits_{i=0}^{n-1} (B_{t_{i+1}}-B_{t_{i}})^{2} f^{\prime\prime}(B_{t_{i}}) \to \int^{t}_{0}f^{\prime\prime}(B_{s})\mathrm{d}s$
- Term 3: $(B_{t_{i+1}}-B_{t_{i}})^{2} \sim t_{i+1} - t_{i}$, so this term converge to zero.

>[!theorem] Itô's formulae
>Integral form:
>$$\color{red}\boxed{f(B_{t})-f(B_{0}) = \int^{t}_{0} f^{\prime}(B_{s})\mathrm{d}B_{s} + \frac{1}{2} \int^{t}_{0} f^{\prime\prime}(B_{s})\mathrm{d}s}$$
Differential form:
$$\color{red}\boxed{\mathrm{d}f(B_{t}) = f^{\prime}(B_{t})\mathrm{d}B_{t} + \frac{1}{2} f^{\prime\prime}(B_{t})\mathrm{d}t}$$


**e.g.** $f(x) = x^{2}$
**Sol**. We have $B_{t}^{2} = B_{t}^{2}-B_{0}^{2} = 2\int^{t}_{0}B_{s}\mathrm{d}B_{s}+\frac{1}{2}\int^{t}_{0}2\mathrm{d}s$. Then, $\int^{t}_{0}B_{s}\mathrm{d}B_{s}=\frac{1}{2}(B_{t}^{2}-t)$
### Chain rule 
Suppose: $\mathrm{d}X_{t} = Y_{t}\mathrm{d}t + Z_{t}\mathrm{d}B_{t}$
Recall the chain rule in calculus, suppose $\mathrm{d}f(t) = g(t)\mathrm{d}t$, then $\mathrm{d}h\left(f(t)\right) = h^{\prime}\left(f(t)\right)g(t)\mathrm{d}t$
Calculate $\mathrm{d}f(X_{t}) = ?$
Idea: telescope sum, for each term:
$f(X_{t_{i+1}})-f(X_{t_{i}}) = (X_{t_{i+1}}-X_{t_{i}})f^{\prime}(X_{t_{i}}) + \frac{1}{2}(X_{t_{i+1}}-X_{t_{i}})^{2} f^{\prime\prime}(X_{t_{i}}) + o(\left|X_{t_{i+1}}-X_{t_{i}}\right|^2)$
- Term 1 $\approx f^{\prime}\left(X_{t_{i}})[Y_{t_{i}}(t_{i+1}-t_{i}) + Z_{t_{i}}(B_{t_{i+1}} - B_{t_{i}})\right]$
- Term 2 $\approx \frac{1}{2}f^{\prime\prime}(X_{t_{i}}) [Y_{t_{i}}(t_{i+1}-t_{i}) + Z_{t_{i}}(B_{t_{i+1}} - B_{t_{i}})]^{2} \approx \frac{1}{2}f^{\prime\prime}(X_{t_i})Z_{t_{i}}^{2}(B_{t_{i+1}} - B_{t_{i}})^{2}$
- Term 3: high order, converge to zero after summation.
It can be shown:
$$\sum\limits_{i=0}^{n-1} f^{\prime\prime}(X_{t_i})Z_{t_{i}}^{2}(B_{t_{i+1}} - B_{t_{i}})^{2} \to \int_{0}^{t}f^{\prime\prime}(X_{s})Z_{s}^{2}\mathrm{d}s$$
So, we have chain rule in Itô's calculus:
$$
f(X_{t})-f(X_{0}) = 
\int_{0}^{t}f^{\prime}(X_{s})\mathrm{d}X_{s} + \frac{1}{2}\int_{0}^{t}f^{\prime\prime}(X_{s})Z_{s}^{2}\mathrm{d}s
$$
And differential form is:
$$\mathrm{d}f(X_t)=f^{\prime}(X_{t})\mathrm{d}X_{t} + \frac{1}{2}f^{\prime\prime}(X_{t})Z_{t}^{2}\mathrm{d}t$$

Indeed, we define:
$$\begin{aligned}
\langle X\rangle_{t} &:= \lim\limits_{n\to +\infty}\sum\limits_{i=0}^{n-1}(X_{t_{i+1}}-X_{t_{i}})^{2} \\
&= \int_{0}^{t}Z_{s}^{2}\mathrm{d}s
\end{aligned}$$
Then, $\mathrm{d}\langle X \rangle_{t}=Z_{t}^{2}\mathrm{d}t$.
So, 
$$\color{red}\boxed{\mathrm{d}f(X_{t}) = f^{\prime}(X_{t})\mathrm{d}X_{t} + \frac{1}{2} f^{\prime\prime}(X_{t})\mathrm{d}\langle X \rangle_{t}}$$
**Extension**
Non-time homogeneous:
$$\mathrm{d}f(t, X_{t}) = \frac{\partial f}{\partial t}(t, X_{t})\mathrm{d}t + \frac{\partial f}{\partial X}(t, X_{t})\mathrm{d}X_{t} + \frac{1}{2} \frac{\partial^{2} f}{\partial X^{2}}(t, X_{t}) \mathrm{d}\langle X\rangle_{t}$$
Suppose that $\mathbf{X}_{t} = \mathbf{Y}_{t}\mathrm{d}t + \mathbf{Z}_{t}\mathrm{d}\mathbf{B}_{t}$, where $\mathbf{X}_{t}, \mathbf{Y}_{t} \in \mathbb{R}^{d}$, $\mathbf{Z}_{t} \in \mathbb{R}^{d \times d}$ and $(\mathbf{B}_{t}:t\ge 0)$ is d-dim BM.
$$\begin{align}
\mathrm{d}f(\mathbf{X}_{t}) &= \langle \nabla f(\mathbf{X}_{t}), \mathbf{Y}_{t} \rangle \mathrm{d}t + \langle \nabla f(\mathbf{X}_{t}), \mathbf{Z}_{t} \mathrm{d}\mathbf{B}_{t} \rangle + 
\color{red}{\frac{1}{2} \mathrm{Tr}(\mathbf{Z}_{t}^{\top}\nabla^{2}f(\mathbf{X}_{t})\mathbf{Z}_{t}) \mathrm{d}t}\\
&= \langle \nabla f(\mathbf{X}_{t}), \mathbf{Y}_{t} \rangle \mathrm{d}t + \langle \nabla f(\mathbf{X}_{t}), \mathbf{Z}_{t} \mathrm{d}\mathbf{B}_{t} \rangle + 
\color{red}{\frac{1}{2} \mathrm{Tr}(\nabla^{2}f(\mathbf{X}_{t})\mathbf{Z}_{t}\mathbf{Z}_{t}^{\top}) \mathrm{d}t}
\end{align}$$
> Consider the 2nd order term in Taylor expansion $\frac{1}{2} \left(\mathbf{Z}_{t_{i}}\left( \mathbf{B}_{t_{i+1}} - \mathbf{B}_{t_{i}} \right)\right)^{\top} \nabla^{2}f(\mathbf{X}_{t_{i}}) \left(\mathbf{Z}_{t_{i}}\left( \mathbf{B}_{t_{i+1}} - \mathbf{B}_{t_{i}} \right)\right)$

## Stochastic Differential Equation and Diffusion Process
Diffusion process is defined as: $\mathrm{d}\mathbf{X}_{t} = \mathbf{b}_{t}(\mathbf{X}_{t})\mathrm{d}t + \mathbf{\Sigma}_{t}(\mathbf{X}_{t})^{\frac{1}{2}}\mathrm{d}\mathbf{B}_{t}$
- Is a Markov process.
- Is a solution to an SDE. (Strong solution exists and is unique when $(\mathbf{b}, \mathbf{\Sigma})$ are Lipschitz)

**e.g.** **Ornstein-Uhlenbeck process**. $\mathrm{d}\mathbf{X}_{t} = -\mathbf{X}_{t}\mathrm{d}t + \mathrm{d}\mathbf{B}_{t}$. (In general, $\mathrm{d}\mathbf{X}_{t} = \mathbf{A}_{t} \mathbf{X}_{t}\mathrm{d}t + \mathbf{M}_{t} \mathrm{d}\mathbf{B}_{t}$, where $\mathbf{A}_t$, $\mathbf{M}_{t} \in \mathbb{R}^{d\times d}$)
Note that $\mathrm{d}(e^{t}\mathbf{X}_{t}) = e^{t}\mathbf{X}_{t}\mathrm{d}t + e^{t} \mathrm{d}\mathbf{X}_{t} = e^{t}\mathbf{X}_{t}\mathrm{d}t + e^{t}(-\mathbf{X}_{t}\mathrm{d}t + \mathrm{d}\mathbf{B}_{t}) = e^{t}\mathrm{d}\mathbf{B}_{t}$. 
Then, $\mathbf{X}_{t}= e^{-t}(\int_{0}^{t}e^{s}\mathrm{d}\mathbf{B}_{s} + \mathbf{X}_{0})$
Finally, $\mathbf{X}_{t} \sim \mathcal{N}\left(e^{-t}\mathbf{X}_{0}, {\color{red}{(e^{-2t}\int_{0}^{t}e^{2s}\mathrm{d}s) \mathbb{I}_{d}}}\right) = \mathcal{N}\left(e^{-t}\mathbf{X}_{0}, {\color{red}{\frac{1-e^{-2t}}{2} \mathbb{I}_{d}}}\right)$

**e.g.** **Langevin diffusion**. $\mathrm{d}\mathbf{X}_{t}=- \frac{1}{2}\nabla f(\mathbf{X}_{t})\mathrm{d}t + \mathrm{d}\mathbf{B}_{t}$. Convergence: Next lecture

**e.g.** **Black-Scholes model**. $\mathrm{d}X_{t} = \mu X_{t}\mathrm{d}t + \sigma X_{t} \mathrm{d}B_{t}$, $X_{0}\gt 0$
Let $S_{t}=X_{0}\exp(at + b B_{t})$, calculate that $\mathrm{d} S_{t} = aX_{0}\exp(at + bB_{t})\mathrm{d}t + bX_{0}\exp(at+bB_{t})\mathrm{d}B_{t} + \frac{1}{2}b^{2}X_{0}\exp(at+bB_{t})\mathrm{d}t$
Then, $\mathrm{d}S_{t} = (a+\frac{b^{2}}{2})X_{0}\exp(at + bB_{t})\mathrm{d}t + bX_{0}\exp(at+bB_{t})\mathrm{d}B_{t} = \left(a+\frac{b^{2}}{2}\right)S_{t}\mathrm{d}t + bS_{t}\mathrm{d}B_{t}$
Let $a=\mu - \frac{\sigma^{2}}{2}$, $b = \sigma$, $X_{t} = X_{0}\exp((\mu - \frac{\sigma^{2}}{2})t + \sigma B_{t})$ is the solution. "geometric BM"
- e.g. If $\mu \lt \frac{\sigma^{2}}{2}$, $t \to 0$, $X_{t} \to 0$ (exponentially fast). In ML, this corresponds to a stochastic optimization problem.

# Lecture 2. Fokker-Planck equation, diffusion processes, convergence of diffusion process, coupling and mixing time

## Diffusion process
For Diffusion process(time- homogeneous): $\mathrm{d}\mathbf{X}_{t} = \mathbf{b}(\mathbf{X}_{t})\mathrm{d}t + \mathbf{\Sigma}(\mathbf{X}_{t})^{\frac{1}{2}}\mathrm{d}\mathbf{B}_{t}$
We want to formulate its characterization:
**e.g.** Analogy to Kolmogorov-Chapman Equation in Markov Chain
We have $X_{0}$, $\cdots$, $X_{t}$ in Markov Chain with transition matrix $\mathbf{P}$
- If $X_{0} \sim \pi_{0}$, then $X_{t} \sim \pi_{0}\mathbf{P}^{t}$
- For function $f$ on state space, $\mathbb{E}[f(X_{t})\mid X_{0}=x] = (\mathbf{P}^{t}f)(x)$
Important properties: **Stationary**, **Convergence**, **Rate**...

**For the first question**
Suppose we have a (**smooth** enough) potential function $f$
Question: What is $\mathbb{E}[f(\mathbf{X}_{t})\mid \mathbf{X}_{0}=\mathbf{x}]$ where $\mathbf{X}_{t}$ follows $\mathrm{d}\mathbf{X}_{t} = \mathbf{b}(\mathbf{X}_{t})\mathrm{d}t + \mathbf{\Sigma}(\mathbf{X}_{t})^{\frac{1}{2}}\mathrm{d}\mathbf{B}_{t}$
$$\begin{align}
\mathbb{E}[f(\mathbf{X}_{T})\mid \mathbf{X}_{0}=\mathbf{x}] &= f(\mathbf{x}) + 
\mathbb{E}\bigg[\int_{0}^{T}\nabla f(\mathbf{X}_{t})^{\top}\mathbf{b}(\mathbf{X}_{t})\mathrm{d}t + \underbrace{{\color{red}{\cancel{\int_{0}^{T}\nabla f(\mathbf{X}_{t})^{\top}\mathbf{\Sigma}(\mathbf{X}_{t})^{\frac{1}{2}}\mathrm{d}\mathbf{B}_{t}}}}}_{\text{martingale}} \\
&\quad\quad\quad\quad\quad +\frac{1}{2} \int_{0}^{T}\mathrm{Tr}(\nabla^{2}f(\mathbf{X}_{t})\mathbf{\Sigma}(\mathbf{X}_{t}))\mathrm{d}t \bigg] \\
&= f(\mathbf{x}) + \mathbb{E}\left[\int_{0}^{T}\left[\nabla f(\mathbf{X}_{t})^{\top}\mathbf{b}(\mathbf{X}_{t}) + 
\frac{1}{2} \mathrm{Tr}(\nabla^{2}f(\mathbf{X}_{t})\mathbf{\Sigma}(\mathbf{X}_{t})) \right]\mathrm{d}t\right]
\end{align}$$
Then, calculate that
$$\lim\limits_{T \to 0^{+}} \frac{\mathbb{E}[f(\mathbf{X}_{T})\mid \mathbf{X}_{0}=\mathbf{x}] - f(\mathbf{x})}{T}
= \nabla f(\mathbf{X}_{t})^{\top}\mathbf{b}(\mathbf{X}_{t}) + 
\frac{1}{2} \mathrm{Tr}(\nabla^{2}f(\mathbf{X}_{t})\mathbf{\Sigma}(\mathbf{X}_{t}))$$
Analogous to Markov Chains, we define a operator $(\mathcal{P}_{t})_{t\ge 0}$ satisfying $(\mathcal{P}_{t}f)(\mathbf{x}) = \mathbb{E}[f(\mathbf{X}_{t})\mid \mathbf{X}_{0}=\mathbf{x}]$. We call $(\mathcal{P}_{t})_{t\ge 0}$ as semi-group
- Identity element: $\mathcal{P}_{0} = \mathbb{I}: f \mapsto f$
- Multiplication: $\mathcal{P}_{t} \circ \mathcal{P}_{s} = \mathcal{P}_{t+s}$
- No inverse element.
Let $\mathcal{A} = \frac{\mathrm{d}\mathcal{P}_t}{\mathrm{d}t} \bigg|_{t=0}$, then $\mathcal{A}f(\mathbf{x}) = \nabla f(\mathbf{X}_{t})^{\top}\mathbf{b}(\mathbf{X}_{t}) + \frac{1}{2} \mathrm{Tr}(\nabla^{2}f(\mathbf{X}_{t})\mathbf{\Sigma}(\mathbf{X}_{t}))$
$\mathcal{A}$ is a linear operator, $\mathcal{A}(\lambda f_{1}+ \mu f_{2}) = \lambda \mathcal{A}f_{1} + \mu \mathcal{A}f_{2}$
**e.g.** For finite-dim matrix $\mathbf{A}$, if $\frac{\mathrm{d}{P}_t}{\mathrm{d}t} = \mathbf{A} {P}_t$, then $P_{t}=P_{0}\exp(t \mathbf{A})$

## Fokker-Planck Equation
Let $\pi_{t}$ be the density of $\mathbf{X}_{t}$, then,
$$\begin{align}
\frac{\mathrm{d}}{\mathrm{d}t} \mathbb{E}\left[f(\mathbf{X}_{t})\right] 
&= \frac{\mathrm{d}}{\mathrm{d}t}\int_{\mathbb{R}^{d}} f(\mathbf{x}) \pi_{t}(\mathbf{x})\mathrm{d}\mathbf{x}
\\&= \int_{\mathbb{R}^{d}} f(\mathbf{x}) \frac{\partial\pi_{t}}{\partial t}(\mathbf{x}) \mathrm{d}\mathbf{x}
\end{align}$$
On the other hand,
$$\begin{align}
\frac{\mathrm{d}}{\mathrm{d}t} \mathbb{E}\left[f(\mathbf{X}_{t})\right] 
&= \frac{\mathrm{d}}{\mathrm{d}t} \mathbb{E}\left[(\mathcal{P}_{t}f)(\mathbf{X}_{0})\right] 
\\&= \mathbb{E}\left[\frac{\mathrm{d}}{\mathrm{d}t} (\mathcal{P}_tf)(\mathbf{X}_{0})\right]
\\&=\mathbb{E}\left[(\mathcal{A}\mathcal{P}_{t}f)(\mathbf{X}_{0}) \right]
\end{align}$$
Let $t=0$, then,
$$\int_{\mathbb{R}^{d}}  f(\mathbf{x}) \frac{\partial\pi_{t}(\mathbf{x})}{\partial t}\bigg|_{t=0} \mathrm{d}\mathbf{x} = \int_{\mathbb{R}^{d}} \mathcal{A}f(\mathbf{x})\pi_{0}(\mathbf{x})\mathrm{d}\mathbf{x}$$
>[!note] Integration-by-parts formulae
>Single variable: $$\color{red}\boxed{\int_{a}^{b}f^{\prime}(x)g(x) \mathrm{d}x = f(x)g(x)\bigg|_{a}^{b} - \int_{a}^{b}f(x)g^{\prime}(x)\mathrm{d}x}$$
>Multivariate: For bounded domain $\Omega$ (with smooth boundary), if $f(x)g(x)\bigg|_{\partial\Omega}=0$, then
>$$\color{red}\boxed{\int_{\Omega} \nabla f(x) g(x) \mathrm{d}x = -\int_{\Omega} f(x) \nabla g(x) \mathrm{d}x}$$
In general, we have
$$\color{red}\boxed{\int_{\Omega} \nabla f(x)g(x) \mathrm{d}x = \oint_{\partial \Omega} f(x)g(x) \mathrm{d}\mathbf{n}(x) -\int_{\Omega} f(x)\nabla g(x) \mathrm{d}x}$$

A non-rigorous proof: Let $\Omega = \mathbb{B}(0, \mathbb{R})$, then
$$\begin{align}
\left|
\int_{\Omega}f(\mathbf{x}) \partial_{t} \pi_{0}\mathrm{d}\mathbf{x} - 
\int_{\mathbb{R}^d}f(\mathbf{x}) \partial_{t} \pi_{0}\mathrm{d}\mathbf{x}
\right| \to 0
\end{align}$$
Similarly for $\mathcal{A}f \cdot \pi_{0}$.
$$\begin{align}
\int_{\Omega} \mathcal{A}f(\mathbf{x}) \pi_{0}(\mathbf{x}) \mathrm{d}\mathbf{x} 
&= \int_{\Omega}\nabla f(\mathbf{x})^{\top}\mathbf{b}(\mathbf{x}) \pi_{0}(\mathbf{x}) \mathrm{d}\mathbf{x} + \frac{1}{2} \int_{\Omega}\mathrm{Tr}(\mathbf{\Sigma}(\mathbf{x}) \nabla^{2}f(\mathbf{x}))\pi_{0}(\mathbf{x})\mathrm{d}\mathbf{x}
\\&=\int_{\Omega} \left[ \nabla f(\mathbf{x})^{\top}\mathbf{b}(\mathbf{x}) \pi_{0}(\mathbf{x}) \mathrm{d}\mathbf{x} + \frac{1}{2} \mathrm{Tr}(\mathbf{\Sigma}(\mathbf{x}) \nabla^{2}f(\mathbf{x}))\pi_{0}(\mathbf{x}) \right] \mathrm{d}\mathbf{x}
\end{align}$$
**For the first term**,
$$\begin{align}
\text{First term} &=
\oint_{\partial \Omega}\pi_{0}(\mathbf{x}) f(\mathbf{x}) \mathbf{b}(\mathbf{x})^{\top}\mathrm{d}\mathbf{n}(\mathbf{x}) - \int_{\Omega}f(\mathbf{x}) \nabla(\pi_{0}\mathbf{b})(\mathbf{x}) \mathrm{d}\mathbf{x}
\end{align}$$
as $\Vert \mathbf{x} \Vert \to + \infty$, $f(\mathbf{x}) \mathbf{b}(\mathbf{x})^{\top}$ grows polynomially; while in $\left|\partial \Omega\right| = C_{d}\mathbb{R}^d$, $\pi_{0}(\mathbf{x}) \le C_{1}\exp(-C_{2}\Vert \mathbf{x} \Vert^{2})$.
Then, $\oint_{\partial \Omega}\pi_{0}(\mathbf{x}) f(\mathbf{x}) \mathbf{b}(\mathbf{x})^{\top}\mathrm{d}\mathbf{n}(\mathbf{x}) \to 0$ at $\partial \Omega$.

**For the second term**,
$$\begin{align}
\text{Second term} &=  \int_{\mathbb{R}^{d}}\mathrm{Tr}(\nabla^{2}f(\mathbf{x})\mathbf{\Sigma}(\mathbf{x}))\pi_{0}(\mathbf{x})\mathrm{d}\mathbf{x}
\\&=-\int_{\mathbb{R}^{d}} \nabla f(\mathbf{x}) \cdot (\nabla \cdot \pi \mathbf{\Sigma})(\mathbf{x}) \mathrm{d}\mathbf{x}
\\&=\int_{\mathbb{R}^{d}}f(\mathbf{x}) \nabla^{2}(\pi \mathbf{\Sigma})(\mathbf{x})\mathrm{d}\mathbf{x}
\end{align}$$
(For simplicity, ignore $\text{boundary term} \to 0$)

**Putting them together**,
$$\begin{align}
\int f(\mathbf{x}) \partial_{t}\pi_{0}(\mathbf{x})\mathrm{d}\mathbf{x} = \int f(\mathbf{x}) \left[-\nabla \cdot (\pi_{0}\mathbf{b})(\mathbf{x}) + \frac{1}{2} \nabla^{2}(\pi_{0}\mathbf{\Sigma})(\mathbf{x}) \right] \mathrm{d}\mathbf{x}
\end{align}$$
so (by time-homogenous), we get **Fokker-Planck equation**:
$$\color{red}\boxed{\partial_{t}\pi_{t}(x) = -\nabla \cdot (\pi_{t}\mathbf{b})(\mathbf{x}) + \frac{1}{2} \nabla^{2}(\pi_{t}\mathbf{\Sigma})(\mathbf{x})}$$
**Remark**: we got adjoint operator: $\mathcal{A}^{\star}\pi = -\nabla (\pi_{t}\mathbf{b})(\mathbf{x}) + \frac{1}{2} \nabla^{2}(\pi_{t}\mathbf{\Sigma})(\mathbf{x})$
Let $\langle f, g\rangle = \int_{\mathbb{R}^{d}} fg \mathrm{d}\mathbf{x}$, then we have $\langle \mathcal{A}f, \pi_{t} \rangle = \langle f, \partial_{t} \pi \rangle$, so $\mathcal{A}^{\star}\pi = \partial_{t} \pi = -\nabla \cdot (\pi_{t}\mathbf{b})(\mathbf{x}) + \frac{1}{2} \nabla^{2}(\pi_{t}\mathbf{\Sigma})(\mathbf{x})$

**e.g.** $\mathrm{d}\mathbf{X}_{t} = \mathrm{d}\mathbf{B}_{t}$. Then, we get $\partial_{t}\pi_{t} = \frac{1}{2} \Delta \pi_{t}$. (Fundamental solution: Gaussian convolution)

**e.g.(Langevin)**. $\mathrm{d}\mathbf{X}_{t} = -\nabla f(\mathbf{X}_{t})\mathrm{d}t + \sqrt{2} \mathrm{d}\mathbf{B}_{t}$. Then, we get $\partial_{t}\pi_{t} = \nabla \cdot (\pi \nabla f) + \Delta \pi_{t}$

## Sampling Problem and Coupling
Given $f: \mathbb{R}^{d} \to \mathbb{R}$, generate a sample from $\pi(\mathbf{x}) = \frac{\exp(-f(\mathbf{x}))}{\int_{\mathbb{R}^{d}} \exp(-f(\mathbf{y}))\mathrm{d}\mathbf{y}}$
Basic idea:
- Importance sampling
- Rejection sampling
scales poorly with high dim.

**MCMC** (Markov Chain Monte Carlo): Run a stochastic process with **stationary distribution** $\pi$

**Stationary distribution of Langevin diffusion**
Recall, $\partial_{t}\pi_{t} = \nabla \cdot (\pi \nabla f) + \Delta \pi_{t}$. Its stationary condition is $\nabla \cdot (\pi \nabla f) + \Delta \pi = 0$
Let $\pi = \exp(-f)$, then, 
$$\begin{align}
\nabla \cdot (\pi \nabla f) &= \nabla \cdot(\exp(-f) \nabla f)
\\&=\Delta f \cdot \exp(-f) - |\nabla f|^{2}\exp(-f)
\end{align}$$
$$\begin{align}
\Delta exp(-f) &= \nabla \cdot (\nabla \exp(-f)) \\ 
&=\nabla \cdot (-\nabla f \cdot \exp(-f)) \\
&=-\Delta f \cdot \exp(-f) + |\nabla f|^{2}\exp(-f)
\end{align}$$
so $\pi \propto \exp(-f)$ is a stationary distribution.
- $\exists !$ under weak condition.
- Convergence (rate) in what sense?

**Distance** (divergence) between probability distribution:
**Total variation**:
$$d_{\mathrm{TV}}(\mathcal{P}, \mathcal{Q}) = \frac{1}{2}\int\left|p(x) - q(x)\right|\mathrm{d}x = \sup\limits_{\Vert f\Vert_{\infty} \le 1} \left|\mathbb{E}_\mathcal{P}f(x) - \mathbb{E}_\mathcal{Q}f(x)\right|$$
**Kullback-Leibler**:
$$\mathcal{D}_\mathrm{KL}(\mathcal{P}\Vert \mathcal{Q}) = \mathbb{E}_\mathcal{P} \left[\log \frac{p(x)}{q(x)}\right]$$
**Pinsker's inequality**:
$$d_\mathrm{TV}(\mathcal{P}, \mathcal{Q}) \le \sqrt{\frac{1}{2} \mathcal{D}_\mathrm{KL}(\mathcal{P}\Vert \mathcal{Q})}$$

**Wasserstein distance**
Let $X \sim \mathcal{P}$, $Y \sim \mathcal{Q}$.
**Coupling**: Find a joint distribution $\gamma$, s.t. $\gamma\bigg|_{X}= \mathcal{P}$, $\gamma\bigg|_{Y} = \mathcal{Q}$.
Then we can define **Wasserstein distance** as follows,
$$\begin{align}
\mathcal{W}_{1}(\mathcal{P}, \mathcal{Q}) &= {
\inf\limits_{\gamma \in \mathrm{Coupling}(\mathcal{P}, \mathcal{Q})} \mathbb{E}_\gamma\left[\Vert X - Y \Vert\right]
}
\\&=\sup\limits_{\Vert\nabla f \Vert_{2} \le 1} \left|\mathbb{E}_\mathcal{P} f(x) - \mathbb{E}_\mathcal{Q} f(x) \right|
\\
\mathcal{W}_{2}(\mathcal{P}, \mathcal{Q}) &= \sqrt{
\inf\limits_{\gamma \in \mathrm{Coupling}(\mathcal{P}, \mathcal{Q})} \mathbb{E}_\gamma\left[\Vert X - Y \Vert^{2}\right]
}
\end{align}$$
By Cauchy-Schwarz inequality, $\mathcal{W}_{1}(\mathcal{P}, \mathcal{Q}) \le \mathcal{W}_{2}(\mathcal{P}, \mathcal{Q})$

### Convergence rate of Langevin diffusion
Assumption: $\nabla^{2}f \succeq \lambda \mathbb{I}_{d}$, $\forall \mathbf{x}$, for some $\lambda \gt 0$
Strong convexity (assumption above) implies
$$\langle \nabla f(\mathbf{x}) - \nabla f(\mathbf{x}), \mathbf{x} - \mathbf{y} \rangle \ge \lambda \Vert \mathbf{x} - \mathbf{y} \Vert^{2}$$
>[!proof]
>By the following calculation, it is trivial.
>$$\nabla f(\mathbf{x}) - \nabla f(\mathbf{y}) = \int_{0}^{1}\nabla^{2}f\left(t \mathbf{x} + (1-t) \mathbf{y}\right)(\mathbf{x}-\mathbf{y})\mathrm{d}t$$

**Goal**: construct a coupling between $\mathbf{X}_{T}$ (time $T$ marginal ($\pi_{T}$) of diffusion) and $\mathbf{X}^{\star}$(distribution $\pi$)
Let $\mathrm{d}\mathbf{X}_{t} = -\nabla f(\mathbf{X}_{t})\mathrm{d}t + \sqrt{2}\mathrm{d}\mathbf{B}_{t}$, $\mathbf{X}_{0} = \mathbf{x}_{0}$ and $\mathrm{d}\mathbf{X}_{t}^{\star} = -\nabla f(\mathbf{X}_{t}^{\star})\mathrm{d}t + \sqrt{2}\mathrm{d}\mathbf{B}_{t}$, $\mathbf{X}_{0}^{\star} \sim \pi$.
We have $\mathbf{X}_{T}^{\star}\overset{\mathrm{d}}{=}\mathbf{X}^{\star}$. We want to construct "Synchronous coupling": same BM.
Let $\mathcal{H}_{t} := \mathbb{E}[\Vert \mathbf{X}_{t} - \mathbf{X}_{t}^{\star}\Vert^{2}]$
Calculate $\mathrm{d}(\mathbf{X}_{t} - \mathbf{X}_{t}^{\star}) = -(\nabla f(\mathbf{X}_{t}) - \nabla f(\mathbf{X}_{t}^{\star}))\mathrm{d}t$
Then, 
$$\begin{align}
\frac{\mathrm{d}\mathcal{H}_{t}}{\mathrm{d}t} &=
\frac{\mathrm{d}}{\mathrm{d}t}\mathbb{E}[\Vert \mathbf{X}_{t} - \mathbf{X}_{t}^{\star}\Vert^{2}]
\\&=-2 \mathbb{E}\left[\langle \mathbf{X}_{t} - \mathbf{X}_{t}^{\star}, \nabla f(\mathbf{X}_{t}) - \nabla f(\mathbf{X}_{t}^\star) \rangle\right]
\\&\le-2 \lambda \mathbb{E}\left[ \Vert \mathbf{X}_{t} - \mathbf{X}_{t}^{\star}\Vert^{2} \right]
\\&=-2 \lambda \mathcal{H}_{t}
\end{align}$$
Let $\Phi_{t} = \exp(2 \lambda t) \mathcal{H}_{t}$, then $\frac{\mathrm{d}\Phi}{\mathrm{d}t} \le 0$, so $\Phi_{t} \le \Phi_{0}=\mathcal{H}_{0}$, so $\mathcal{H}_{t} \le \exp(-2\lambda t)\mathcal{H}_{0}$.
Then,
$$\mathcal{W}_{2}^{2}(\pi_{T}, \pi) = \inf \mathcal{H}_{T}\le \mathcal{H}_{T} \le \exp(-2\lambda T) \mathbb{E}\left[\Vert \mathbf{X}_{0} - \mathbf{X}_{0}^{\star}\Vert^{2} \right] \to 0$$
**Extension**. Underdamped Langevin
[[1707.03663] Underdamped Langevin MCMC: A non-asymptotic analysis](https://arxiv.org/abs/1707.03663)
$$\begin{cases}
\mathrm{d}\mathbf{v}_{t} = -\gamma \mathbf{v}_{t}\mathrm{d}t - u \nabla f(\mathbf{x}_{t})\mathrm{d}t + \sqrt{2\gamma u}\mathrm{d}\mathbf{B}_{t} \\
\mathrm{d}\mathbf{x}_{t} = \mathbf{v}_{t} \mathrm{d}t
\end{cases}$$
Use Fokker-Planck equation, let $\pi_{t}: \mathbb{R}^{2d} \to \mathbb{R}_{+}$ be the density function.
Then, 
$$\boxed{\partial_{t}\pi_{t} = \gamma \nabla_{\mathbf{v}}\cdot(\pi \mathbf{v}) + u \nabla_{\mathbf{v}}\cdot(\pi \nabla f(\mathbf{x})) - \nabla_{\mathbf{x}}\cdot(\pi \mathbf{v}) + \gamma u \Delta_{\mathbf{v}}\pi}$$
It stationary distribution: $\pi(\mathbf{x}, \mathbf{v}) \propto exp(-(f(\mathbf{x})+ \frac{ \Vert \mathbf{v}\Vert_{2}^{2} }{2u}))$

**Convergence**: still synchronous coupling (assuming strong convexity)
Construct Lyapunov function:
$$\begin{align}
\mathcal{H}_{t} &= \mathbb{E}\left[\left\Vert 
\begin{pmatrix} 1  & 1 \\ 0 & 1\end{pmatrix}
\begin{pmatrix} \mathbf{x}_{t} - \mathbf{x}_{t}^{\star} \\ \mathbf{v}_{t} - \mathbf{v}_{t}^{\star}\end{pmatrix}
\right\Vert_{2}^{2}\right]
\end{align}$$
Let$\mathbf{z}_{t} = \mathbf{x}_{t} - \mathbf{x}_{t}^{\star}$, $\mathbf{y}_{t}=\mathbf{v}_{t} - \mathbf{v}_{t}^{\star}$, then, 
$$\begin{align}
\frac{\mathrm{d}\mathcal{H}_{t}}{\mathrm{d}t} &= 
2\mathbb{E}\left[
\begin{pmatrix}
\mathbf{z}_{t} + \mathbf{y}_{t} &  \mathbf{y}_{t} 
\end{pmatrix}
\begin{pmatrix}
(1-\gamma)\mathbf{y}_{t} - u \left(\nabla f(\mathbf{x}_{t}) - \nabla f(\mathbf{x}_{t}^{\star})\right) \\ -\gamma\mathbf{y}_{t}  - u \left(\nabla f(\mathbf{x}_{t}) - \nabla f(\mathbf{x}_{t}^{\star})\right)
\end{pmatrix}
\right]
\end{align}$$
>[!note] Detour
>Stability of dynamic system $\mathrm{d}\mathbf{x}_{t} = \mathbf{A}\mathbf{x}_{t}\mathrm{d}t$
>If $\frac{\mathbf{A}+\mathbf{A}^{\top}}{2}$ has negative eigenvalues, then exp. converge to 0

$\nabla f$ is nonlinear, but we state that $\nabla f(\mathbf{x}_{t}) - \nabla f(\mathbf{x}_{t}^{\star}) = \int_{0}^{1} \nabla^{2}f(\beta \mathbf{x}_{t} + (1-\beta)\mathbf{x}_{t}^{\star})( \mathbf{x}_{t} - \mathbf{x}_{t}^{\star} )\mathrm{d}\beta$
Assume: $\lambda \mathbb{I} \preceq \nabla^{2} f \preceq L \mathbb{I}$
So, $\mathbf{\Lambda}_{t} = \int_{0}^{1} \nabla^{2}f(\beta \mathbf{x}_{t} + (1-\beta)\mathbf{x}_{t}^{\star})\mathrm{d}\beta \in \left[\lambda \mathbb{I}, L \mathbb{I}\right]$
Then, 
$$\begin{align}
\frac{\mathrm{d}\mathcal{H}_{t}}{\mathrm{d}t} &= -
\begin{pmatrix} \mathbf{x}_{t} - \mathbf{x}_{t}^{\star} & \mathbf{v}_{t} - \mathbf{v}_{t}^{\star}\end{pmatrix}
\begin{pmatrix} (\gamma-1)\mathbb{I}_{d} & u \mathbf{\Lambda}_{t}-(\gamma-1)\mathbb{I}_{d} \\ -\mathbb{I}_{d} & \mathbb{I}_d \end{pmatrix}
\begin{pmatrix} \mathbf{x}_{t} - \mathbf{x}_{t}^{\star} \\ \mathbf{v}_{t} - \mathbf{v}_{t}^{\star}\end{pmatrix}
\\&=\begin{pmatrix}
\mathbf{z}_{t} + \mathbf{y}_{t}  &  \mathbf{y}_{t} 
\end{pmatrix}
\mathbf{\delta}_{t}
\begin{pmatrix}
\mathbf{z}_{t} + \mathbf{y}_{t}\\ \mathbf{y}_{t} 
\end{pmatrix}
\end{align}$$
Need $\frac{\mathbf{\delta}_{t}+\mathbf{\delta}_{t}^{\top}}{2}$ negative definite, take $\gamma=2$, $u=\frac{1}{L} \Rightarrow \lambda_{\mathrm{min}}(-\frac{\mathbf{\delta}_{t}+\mathbf{\delta}_{t}^{\top}}{2})\ge \frac{\lambda}{2L}$

# Lecture 3. Functional inequalities and diffusion process convergence

For DTMC (Discrete-time Markov Chain): "Mixing time"
- Coupling
- Spectral gap
**Spectral gap**:
Let stationary state $\pi = \pi \mathbf{P}$, where $\pi \in \mathbb{R}^{l\times n}$, $\mathbf{P} \in \mathbf{R}^{n\times n}$. We have $\pi_{n} = \pi_{0}\mathbf{P}^{n}$. Diagonalize $\mathbf{P} = \mathbf{D} \mathbf{\Lambda} \mathbf{D}^{-1}$, then $\pi_{n} = \pi_{0}\mathbf{D} \mathbf{\Lambda}^{n} \mathbf{D}^{-1}$. Its convergence rate depends on $\frac{1}{1-|\lambda_{2}|}$

## Functional Inequalities
"The correct analogue of spectral gap"
### log-Sobolev Inequality

**Motivation**.
$$\begin{align}
\frac{\mathrm{d}}{\mathrm{d}t} \mathcal{D}_\mathrm{KL} (\pi_{t}\Vert \pi)
&= \int\partial_{t}(\pi_{t} \log \frac{\pi_{t}}{\pi})\mathrm{d}\mathbf{x}
\\&= \int\partial_{t}\pi_{t} \log \frac{\pi_{t}}{\pi} \mathrm{d}\mathbf{x}
+ \int \pi_{t} \partial_{t}\log \pi_{t} \mathrm{d}\mathbf{x}
\\&=\int\left(\nabla \cdot (\pi_{t} \nabla f) + \Delta \pi_{t} \right)\left(\log \frac{\pi_{t}}{\pi} + 1\right)\mathrm{d}\mathbf{x}
\\&=-\int(\pi_{t}\nabla f + \nabla \pi_{t})^{\top}\left(\nabla \log \frac{\pi_{t}}{\pi}\right) \mathrm{d}\mathbf{x} \quad\quad\left( f = -\log\pi, \nabla\pi_{t}=\pi_{t}\nabla\log\pi_{t} \right)
\\&=-\int\Vert \nabla\log\pi_{t}-\nabla\log\pi \Vert_{2}^{2}\pi_{t}\mathrm{d}\mathbf{x}
\\&=-\int\pi_{t} \Vert \nabla\log \frac{\pi_{t}}{\pi} \Vert_{2}^{2}\mathrm{d}\mathbf{x}
\end{align}$$
**Def**. We say $\pi$ satisfies log-Sobolev inequality with constant $C_\mathrm{LSI}$ iff for $\forall \mu$ (sufficiently smooth),
$$
\mathcal{D}_\mathrm{KL}(\mu \Vert \pi) \le C_\mathrm{LSI} \underbrace{{\color{red}{\int \mu(\mathbf{x})\Vert \nabla\log \frac{\mu}{\pi} \Vert_{2}^{2} \mathrm{d}\mathbf{x}}}}_{I(\mu\Vert\pi)\text{: Relative Fisher Information}}
$$
Suppose that LSI holds, we have $$\color{red}{\boxed{\mathcal{D}_\mathrm{KL}(\pi_{t}\Vert\pi) \le\mathcal{D}_\mathrm{KL}(\pi_{0}\Vert\pi)\exp(-\frac{t}{C_\mathrm{LSI}})}}$$**Proof of LSI under strong convexity condition**. (This is an instance of "**interpolation method**")
$$\begin{align}
\frac{\mathrm{d}}{\mathrm{d}t}I(\pi_{t}\Vert\pi)
&= \underbrace{-2 \mathbb{E}\left[\Vert \nabla^{2}\log \frac{\pi_{t}}{\pi} \Vert_{F}^{2}\right]}_{\le 0}

\underbrace{-2\mathbb{E}\left[(\nabla \log \frac{\pi_{t}}{\pi})^{\top}\nabla^{2}f(\nabla\log \frac{\pi_{t}}{\pi}) \right]}_{\le-2 \lambda I(\pi_{t}\Vert\pi)}

\\&\le -2\lambda I(\pi_{t}\Vert\pi)\quad\quad\quad\text{(Under strong convexity)}

\\ &\text{(Then $I(\pi_{t}\Vert\pi) \le I(\pi_{0}\Vert\pi) \exp(-2\lambda t)$)}

\end{align}$$
Also, we have
$$\begin{align}
\frac{\mathrm{d}}{\mathrm{d}t}\mathcal{D}_\mathrm{KL}(\pi_{t}\Vert\pi) = -I(\pi_{t}\Vert\pi)
\end{align}$$
So we have
$$\begin{align}
\mathcal{D}_\mathrm{KL}(\pi_{0}\Vert\pi) &=
\int_{0}^{\infty}I(\pi_{t}\Vert\pi)\mathrm{d}t
\\&\le \int_{0}^{\infty}I(\pi_{0}\Vert\pi) \exp(-2\lambda t)\mathrm{d}t
\\&=\frac{1}{2\lambda}I(\pi_{0}\Vert\pi)
\end{align}$$

### Poincare Inequality

**Motivation**. Let 

$$\begin{align}
\chi^{2}(\mathcal{P}\Vert\mathcal{Q}) &= 
\int q(\mathbf{x})\left(\frac{p(\mathbf{x})}{q(\mathbf{x})}-1\right)^{2}\mathrm{d}\mathbf{x}
\\&=\int p(\mathbf{x})\left(\frac{p(\mathbf{x})}{q(\mathbf{x})}-1\right) \mathrm{d}\mathbf{x}
\end{align}$$
 Then
$$
\begin{align}
\frac{\mathrm{d}}{\mathrm{d}t} \chi^{2}(\pi_{t}\Vert\pi)
&=\frac{\mathrm{d}}{\mathrm{d}t} \int\pi_{t}\left( \frac{\pi_{t}}{\pi}-1 \right)\mathrm{d}\mathbf{x}
\\&= \int \left(\partial_{t}\pi_{t}(\frac{\pi_{t}}{\pi}-1) + \pi_{t}\frac{\partial_{t}\pi_{t}}{\pi}\right)\mathrm{d}\mathbf{x}
\\&= \int \partial_{t}\pi_{t} \left(\frac{2\pi_{t}}{\pi} - 1\right)\mathrm{d}\mathbf{x}
\\&= \int\left(\nabla \cdot (\pi_{t} \nabla f) + \Delta \pi_{t} \right) \left( \frac{2\pi_{t}}{\pi} - 1\right) \mathrm{d}\mathbf{x}
\\&=-\int (\pi_{t} \nabla f + \nabla\pi_{t}) \frac{2\nabla\pi_{t}}{\pi} \mathrm{d}\mathbf{x}  \quad\quad\left( f = -\log\pi, \nabla\pi_{t}=\pi_{t}\nabla\log\pi_{t} \right)
\\&=-2\int \pi_{t}(\nabla\log \frac{\pi_{t}}{\pi})\nabla\left(\frac{\pi_{t}}{\pi}\right) \mathrm{d}\mathbf{x}
\quad\left(\nabla\frac{\pi_{t}}{\pi}= \frac{\pi_{t}}{\pi} \nabla\log \frac{\pi_{t}}{\pi} \right)
\\&=-2\int\pi \Vert \nabla\left(\frac{\pi_{t}}{\pi}\right)  \Vert_{2}^{2}\mathrm{d}\mathbf{x}
\end{align}
$$
**Def**. We say $\pi$ satisfies Poincare Inequality with constant $C_\mathrm{PI}$ iff for $\forall h$ (sufficiently smooth function),
$$
\mathrm{Var}_\pi(h(\mathrm{x})) \le C_\mathrm{PI} \mathbb{E}\left[\Vert\nabla h \Vert^{2}\right]
$$
Suppose that PI holds, we have 
$$\color{red}{\boxed{\chi^{2}(\pi_{t}\Vert\pi)\le\chi^{2}(\pi_{0}\Vert\pi)\exp(- \frac{t}{C_{PI}})}}$$
**Intuition**. Functional inequality $\approx$ Isoperimetry Inequality $\approx$ Difficult to find a cut
Cut $S=S_{1}\oplus S_{2}$, a "good" cut is that: $\mathbb{P}(S_{1})$ and $\mathbb{P}(S_{2})$ big, while $\mathbb{P}(\partial S_{1} \setminus \partial S)$ small

**Isoperimetry.** $$\min\limits_{S_{1}} \frac{\mathbb{P}(\partial S_{1} \setminus \partial S)}{\min(\mathbb{P}(S_{1}), \mathbb{P}(S_{2}))}$$
<div align="center">
<img src="figures/Continuous-time Diffusion/isoperimetry.png" width="450">
</div>

Suppose we have a good cut, we can construct a continuous function valued $0$ in area $S_{1}$, valued $1$ in area $S_{2}$, and interpolation from $0$ to $1$ near $\partial S_{1}$. Then we have $\mathbb{E}\left[\Vert\nabla f \Vert^{2}\right]$ small, while $\mathrm{Var}(f)$ large.

### log-Sobolev inequality and Poincare inequality

>[!note] Compare:
>PI: $\mathrm{Var}_{\pi}(f)\le C_\mathrm{PI}\mathbb{E}_{\pi}[\Vert\nabla f\Vert^{2}]$
>LSI: $\mathcal{D}_\mathrm{KL}(\mu\Vert\pi) \le C_\mathrm{LSI} I(\mu\Vert\pi)$

**Beyond convexity**: An equivalent form of log-Sobolev inequality: 
Change of variable: Let $f = C_{\mathrm{LSI}}\sqrt{ \frac{\mu}{\pi} }$
LSI is equivalent to (for sufficiently smooth function $f$)
$$\color{red}{\boxed{\mathbb{E}_{\pi}[f^{2}\log f^{2}] - \mathbb{E}_{\pi}[f^{2}]\mathbb{E}_{\pi}[\log f^{2}] \le 4C_\mathrm{LSI}\mathbb{E}_{\pi}[\Vert\nabla f\Vert^{2}]}}$$
**LSI implies PI**:
Apply equivalent form of LSI with $f = 1+\epsilon h$, for small $\epsilon$
$$\begin{align}
\mathrm{LHS} &=
\mathbb{E}_{\pi}\left[ (1+2\epsilon h + \epsilon^{2}h^{2})\cdot
2\left(\epsilon h - \frac{1}{2}\epsilon^{2}h^{2} + O(\epsilon^{3})\right) \right] 
\\&- \mathbb{E}_{\pi}[(1+2\epsilon h + \epsilon^{2}h^{2})]\cdot\mathbb{E}_{\pi}[\log\left(1+2\epsilon h + \epsilon^{2}h^{2}\right)] 

\\&=[2\epsilon\mathbb{E}_{\pi}[h]+3\epsilon^{2}\mathbb{E}_{\pi}[h^{2}] + O(\epsilon^{3})] 
\\&-[1+2\epsilon\mathbb{E}_{\pi}[h] + \epsilon^{2}\mathbb{E}[h^{2}]]\cdot[2\epsilon\mathbb{E}_{\pi}[h]-\epsilon^{2}\mathbb{E}_{\pi}[h^{2}] + O(\epsilon^{3})] 

\\&= 4\epsilon^{2}\mathbb{E}_{\pi}[h^{2}] - 4\epsilon^{2} (\mathbb{E}_{\pi}[h])^{2} + O(\epsilon^{3})
\\&= 4\epsilon^{2}\mathrm{Var}_{\pi}(f) + O(\epsilon^{3})

\\ \mathrm{RHS} &= 4\epsilon^{2}C_\mathrm{LSI}\mathbb{E}_{\pi}[\Vert\nabla h\Vert^{2}]
\end{align}$$
We get
$$4\epsilon^{2}\mathrm{Var}_{\pi}(f)+ O(\epsilon^{3}) \le 4\epsilon^{2}C_\mathrm{LSI} \mathbb{E}_{\pi}[\Vert\nabla h\Vert^{2}]$$
So we get Poincare inequality $\mathbb{E}_{\pi}[h^{2}] \le C_\mathrm{LSI} \mathbb{E}_{\pi}[\Vert\nabla h\Vert^{2}]$, $C_{\mathrm{PI}} \le C_{\mathrm{LSI}}$

### Some distribution and its tail bound

**sub-Gaussian**: 
$$\begin{align}

\mathbb{E}[\exp(\lambda(X-\mathbb{E}X))] &\le \exp(\frac{\lambda^{2}\sigma^{2}}{2})\text{, } \forall \lambda \in \mathbb{R}
\\ \iff \mathbb{P}(|X|\ge t) &\le \exp(- \frac{t^{2}}{C \sigma^{2}})\text{, }\forall t

\end{align}$$
**sub-Gaussian random vector**: $\forall \mathbf{u}$, $\Vert \mathbf{u} \Vert_{2} = 1$, $\mathbf{u}^{\top}\mathbf{X}$ is sub-Gaussian

**sub-exponential**:  
$$\begin{align}

\mathbb{E}[\exp(\lambda(X-\mathbb{E}X))] &\le \exp(\frac{\lambda^{2}\alpha^{2}}{2})\text{, when }\lambda \le \frac{1}{C \alpha} 
\\ \iff \mathbb{P}(|X|\ge t) &\le \exp(- \frac{t}{\alpha})\text{, }\forall t

\end{align}$$

**Poincare inequality implies concentration of Lipschitz function**:
For any $1$-Lipschitz function $g: \mathbb{R}^{d} \to \mathbb{R}$
Let moment generating function $m(\lambda) = \mathbb{E}[\exp(\lambda g(\mathbf{x}))]$
By Poincare inequality,
$$\begin{align}
\mathbb{E}[\exp(2\lambda g(\mathbf{x}))] - (\mathbb{E}[\exp(\lambda g(\mathbf{x}))])^{2} &\le C_{\mathrm{PI}} \lambda^{2} \mathbb{E}[\Vert\nabla g\Vert^{2}\cdot\exp(2\lambda g(\mathbf{x}))] \quad\text{(}g\text{ is 1-Lipschitz)}
\\ &\le \lambda^{2} C_\mathrm{PI} \mathbb{E}[\exp(2\lambda g(\mathbf{x}))]
\end{align}$$
So when $\lambda \lt \frac{1}{\sqrt{2C_\mathrm{PI}}}$,
$$\begin{align}
m(\lambda) &\le \frac{1}{1-\lambda^{2}C_\mathrm{PI}} m^{2}(\frac{\lambda}{2})

\\ &\le \frac{1}{1-\lambda^{2}C_\mathrm{PI}} \left(\frac{1}{1- \frac{\lambda^{2}}{4} C_\mathrm{PI}}\right)^{2}m^{4}(\frac{\lambda}{4})

\\&\le \prod\limits_{k=0}^{n} \left(\frac{1}{1- \frac{1}{4^{k}} \lambda^{2} C_\mathrm{PI}}\right)^{2^{k}} m^{2^{n}} (\frac{\lambda}{2^{n+1}})

\end{align}$$
$$\begin{align}

\log\prod\limits_{k=0}^{n} \left(\frac{1}{1- \frac{1}{4^{k}} \lambda^{2} C_\mathrm{PI}}\right)^{2^k}
&=-\sum\limits_{k=0}^{n}2^{k}\log\left(1-\frac{1}{4^{k}} \lambda^{2}C_\mathrm{PI}\right)

\\&=\sum\limits_{k=0}^{n}2^{k}\left(\frac{1}{4^{k}} \lambda^{2}C_\mathrm{PI} + O\left(\frac{\lambda^{4}}{16^{k}}\right)\right)

\\&=\sum\limits_{k=0}^{n}\frac{1}{2^{k}} \lambda^{2}C_\mathrm{PI} + O(\frac{\lambda^{4}}{8^{k}})

\\&=2\lambda^{2}C_\mathrm{PI} - \frac{\lambda^{2}C_\mathrm{PI}}{2^{n}} + O(\frac{\lambda^{4}}{8^{k}})

\end{align}$$
Then, 
$$\begin{align}
m(\lambda) 
&\le \prod\limits_{k=0}^{n} \left(\frac{1}{1- \frac{1}{4^{k}} \lambda^{2} C_\mathrm{PI}}\right)^{2^{k}} m^{2^{n}} \left(\frac{\lambda}{2^{n+1}}\right)\quad\quad\text{Let n}\to\infty

\\&\le\exp(2\lambda^{2}C_\mathrm{PI}) 
\end{align}$$

**e.g.** Let $g(\mathbf{x}) = \Vert\mathbf{x}\Vert_{2}$, $\mathbf{x} \in \mathbb{R}^{d}$. We have, w.h.p. $| \Vert\mathbf{x}\Vert_{2} - \underbrace{\mathbb{E}[\Vert\mathbf{x}\Vert_{2}]}_{\Theta(\sqrt{d})} | \lesssim \underbrace{\sqrt{C_{\mathrm{PI}}}}_{\text{dim-independent}}$
Nearly all mass are in a thin shell.

Following similar arguments, we can prove that LSI $\Rightarrow$ sub-Gaussian concentration.
(and therefore PI ${\nRightarrow}$ LSI)

## Stroock-Holley perturbation principle
**Theorem**. If $\pi$ satisfies LSI/PI with constant $C_\mathrm{LSI}$/$C_\mathrm{PI}$. For $h(\mathbf{x})$ satisfying $\sup\limits_{\mathbf{x}} \Vert h(\mathbf{x})\Vert \le B$, Let distribution $\mu$ satisfies
$$\mu(\mathbf{x}) = \frac{\pi(\mathbf{x})\exp(h(\mathbf{x}))}{\int \pi(\mathbf{s})\exp(h(\mathbf{s}))\mathrm{d}\mathbf{s}}$$
Then $\mu$ satisfies LSI/PI with constant $e^{2B}C_\mathrm{LSI}$/$e^{2B}C_\mathrm{PI}$.

**Proof**. Note that $e^{-B} \le \frac{\mu(\mathbf{x})}{\pi(\mathbf{x})} \le e^{B}$
For PI,
$$\begin{align}
\mathrm{Var}_{\mu}(f(\mathbf{x})) &= \inf\limits_{m \in \mathbb{R}} \mathbb{E}_{\mu}[|f(\mathbf{x}) - m|^{2}] 
\\&\le\inf\limits_{m\in\mathbb{R}} e^{B}\mathbb{E}_{\pi}[|f(\mathbf{x}) - m|^{2}] 
\\&\le e^{B} C_\mathrm{PI} \mathbb{E}_{\pi}[\Vert\nabla f\Vert^{2}]
\\&\le e^{2B}C_\mathrm{PI} \mathbb{E}_{\mu}[\Vert\nabla f\Vert^{2}]
\end{align}$$
For LSI, 
$$\begin{align}

\mathbb{E}_{\mu}[f\log f] - \mathbb{E}_{\mu}[f]\mathbb{E}_{\mu}[\log f] 
&= \inf\limits_{t\ge 0} \mathbb{E}_{\mu}\left[f\log \frac{f}{t}-f+t\right]

\\&\le\inf\limits_{t\ge 0} e^{B} \mathbb{E}_{\pi} \left[f\log \frac{f}{t}-f+t\right]

\\&\le 4e^{B}C_\mathrm{LSI}\mathbb{E}_{\pi}[\Vert\nabla f\Vert^{2}]

\\&\le 4e^{2B}C_\mathrm{LSI}\mathbb{E}_{\mu}[\Vert\nabla f\Vert^{2}]
\end{align}$$

**e.g.** For non-convex, L-smooth function $f$, $|\nabla f(x) - \nabla f(y)|\le L|x-y|$, for $\forall x, y$. Let $x^{\star}$ be a stationary point.
Suppose that function is strongly convex ($\nabla^{2}f \succeq \lambda \mathbb{I}_{d}$) for $x \notin \mathbb{B}(x^{\star}, R)$, only smooth for $x \in \mathbb{B}(x^{\star}, R)$.
We can construct function $\bar{f}$ satisfies $\begin{cases} \text{equals to }f,  & \text{, outside }\mathbb{B}(x^{\star}, R)\\ |\bar{f} - f|\le LR^{2} & \text{, inside }\mathbb{B}(x^{\star}, R)\end{cases}$
For $\pi \propto \exp(-f)$, $C_\mathrm{LSI}(\pi)\le C_\mathrm{LSI}(\exp(-f))\cdot\exp(2LR^{2})\le \frac{\exp(2LR^{2})}{\lambda}$

**Remark**: This bound is near-tight in worst case.
**e.g.** For double-well potential function $f$, $\pi\propto\exp( \frac{-f}{\epsilon} )$. 
Its (rescaled) Langevin diffusion $\mathrm{d}\mathbf{X}_{t} = -\nabla f(\mathbf{X}_{t})\mathrm{d}t + \sqrt{2\epsilon}\mathrm{d}\mathbf{B}_{t}$
Escape time $\tau \approx \exp(\frac{h}{\epsilon})$, where $h$ represents energy barrier height.

### Poincare constant under non-convexity
**Theorem**.(Bakry et. al.) PI holds true under:
(a). $\langle \mathbf{x}, \nabla f(\mathbf{x})\rangle \ge \alpha\Vert\mathbf{x}\Vert$, for $x \notin \mathbb{B}(0, R)$
(b). $a\Vert\nabla f(\mathbf{x})\Vert^{2} - \Delta f(\mathbf{x})\ge C$, for $x \notin \mathbb{B}(0, R)$

**Proof**. 
(i). Within $\mathbb{B}(0, R)$, PI is satisfied. (Use Stroock-Holley perturbation principle)
$$\mu(\mathbf{x}) = \frac{\pi(\mathbf{x}) \mathbb{1}_{\mathbb{B}(0, R)}(\mathbf{x})}{\int \pi(\mathbf{s})\mathbb{1}_{\mathbb{B}(0, R)}(\mathbf{s})\mathrm{d}\mathbf{s}}$$
(ii). If Lyapunov function $W$ satisfies $\mathcal{A}W(\mathbf{x}) \le -\theta W(\mathbf{x}) + b \mathbb{1}_{\mathbb{B}(0, R)}(\mathbf{x})$, then PI is satisfied. ($\theta \lt 0$, $b \lt 0$).
(iii). Verify the condition, $W(\mathbf{x}) = \exp(\gamma\Vert\mathbf{x}\Vert_{2})$ for $\gamma$ sufficiently small.

**Proof for (ii)**. for function f satisfying $\mathbb{E}_{\pi}[f] = 0$
$$\begin{align}
\int f^{2}(\mathbf{x}) \mathrm{d}\pi(\mathbf{x}) &\le 
\underbrace{\int \frac{-\mathcal{A}W}{\theta W}f^{2}\mathrm{d}\pi(\mathbf{x})}
_{\le\int \frac{|\nabla f|^{2}}{\theta}\mathrm{d}\pi(\mathbf{x})}
+ \underbrace{\int \frac{b}{\theta W} \mathbb{1}_{\mathbb{B}(0, R)}(\mathbf{x}) f^{2}\mathrm{d}\pi(\mathbf{x})}_{\text{PI within }\mathbb{B}(0, R)}

\end{align}$$
**KLS conjecture**. Assume $-\log\pi$ convex, $\mathbb{E}_{\pi}[\mathbf{X}] = 0$, $\mathbb{E}_{\pi}[\mathbf{X}\mathbf{X}^{\top}] = \mathbb{I}_{d}$, then $C_\mathrm{PI}(\pi)$ is dim-free.
Chen(2021). $\forall \epsilon \gt 0$, $C_\mathrm{PI}(\pi)$ grows slower that $O(d^{\epsilon})$

## Applications to Non-Convex Optimization

What does stationary distribution give us?
Consider a diffusion process $\mathrm{d}\mathbf{X}_{t} = -\nabla f(\mathbf{X}_{t})\mathrm{d}t + \sqrt{\frac{2}{\beta}}\mathrm{d}\mathbf{B}_{t}$, $\beta \gt 0$. Its stationary distribution $\pi(\mathbf{x})\propto\exp(-\beta f(\mathbf{x}))$ 
Goal: To analyze $\mathbb{E}_{\pi}[f(\mathbf{X})] - f_\mathrm{min} \le \text{?}$
$$\begin{align}
\int \pi(\mathbf{x}) f(\mathbf{x}) \mathrm{d}\mathbf{x}
&= \int\pi(\mathbf{x}) \left(
-\frac{1}{\beta} \log \pi(\mathbf{x}) - \frac{1}{\beta} \mathbf{z}_{\beta}
\right) \mathrm{d}\mathbf{x}

\\&= \frac{1}{\beta} \underbrace{\int \pi(\mathbf{x})\log \frac{1}{\pi(\mathbf{x})} \mathrm{d}\mathbf{x}}_{\text{differential entropy }\le {\text{ D.E. of Gaussian}}}
- \frac{1}{\beta}\log \mathbf{z}_{\beta}

\\&\le \frac{1}{\beta} \frac{d}{2} \log(\mathbb{E}_{\pi}[\Vert\mathbf{X}\Vert^{2}]) - \frac{1}{\beta}\log\int\exp(-\beta f(\mathbf{z}))\mathrm{d}\mathbf{z}

\\
\text{Second term} &= f_\mathrm{min} - \frac{1}{\beta}\log \int \exp(-\beta(f(\mathbf{z}) - f_\mathrm{min}))\mathrm{d}\mathbf{z}
\\&\le f_\mathrm{min} - \frac{1}{\beta} \log \int \underbrace{\exp\left(-\frac{\beta L \Vert\mathbf{x} -\mathbf{x}^{\star}\Vert^{2}}{2}\right)}_{\text{Gaussian p.d.f.}} \mathrm{d}\mathbf{x}
\\&\le f_\mathrm{min} + \frac{d}{\beta}\log (\cdots)
\end{align}$$
Finally,
$$\begin{align}
\mathbb{E}_{\pi}[f(\mathbf{X})] - f_\mathrm{min} \le \frac{d}{\beta}\log(\cdots)
\end{align}$$
**Noise helps!**

# Lecture 4. Discretization of diffusion process, application to MCMC and stochastic optimization

## Discretization

**Forward-Euler method**. Take Langevin diffusion $\mathrm{d}\mathbf{X}_{t}=-\nabla f(\mathbf{X}_{t})\mathrm{d}t + \sqrt{2}\mathrm{d}\mathbf{B}_{t}$ with step size $\eta$.
Then, $\tilde{\mathbf{X}}_{(k+1)\eta} = \tilde{\mathbf{X}}_{k\eta} - \eta \nabla f(\tilde{\mathbf{X}}_{k\eta}) + \sqrt{2\eta} \mathbf{\xi}_{k}$, where $(\mathbf{\xi}_{0}, \mathbf{\xi}_{1}, \mathbf{\xi}_{2}, \cdots) \overset{\text{i.i.d}}{\sim} \mathcal{N}(0, \mathbb{I}_{d})$
Define a stochastic process $\mathrm{d}\tilde{\mathbf{X}}_{t} = -\nabla f(\tilde{\mathbf{X}}_{k\eta}) \mathrm{d}t + \sqrt{2}\mathrm{d}\mathbf{B}_{t}$, for $t \in [\tilde{\mathbf{X}}_{k\eta}, \tilde{\mathbf{X}}_{(k+1)\eta})$
Synchronous coupling: Drive $(\mathbf{X}_{t})_{t\ge 0}$ and $(\tilde{\mathbf{X}}_{t})_{t\ge 0}$ using the same BM.
Then, we get $\mathrm{d}(\mathbf{X}_{t} - \tilde{\mathbf{X}}_{t}) = -(\nabla f (\tilde{\mathbf{X}}_{k\eta}) - \nabla f(\mathbf{X}_{t}))\mathrm{d}t$

>[!note]
>In ML applications. Dependence on:
>(a). Total time
>(b). Problem dimension

$$\begin{align}
\frac{\mathrm{d}}{\mathrm{d}t} \mathbb{E}[\Vert \tilde{\mathbf{X}}_{t} - \mathbf{X}_{t} \Vert_{2}^{2}] 

&= -2\mathbb{E}[\langle
\tilde{\mathbf{X}}_{t} - \mathbf{X}_{t}, \nabla f (\tilde{\mathbf{X}}_{k\eta}) - \nabla f(\mathbf{X}_{t})
\rangle]

\\&\le -2\mathbb{E}[\langle
\tilde{\mathbf{X}}_{t} - \mathbf{X}_{t}, \nabla f (\tilde{\mathbf{X}}_{t}) - \nabla f(\mathbf{X}_{t})
\rangle]
-2\mathbb{E}[\langle
\tilde{\mathbf{X}}_{t} - \mathbf{X}_{t}, \nabla f (\tilde{\mathbf{X}}_{k\eta}) - \nabla f(\tilde{\mathbf{X}}_{t})
\rangle]

\\&\le -2\lambda\mathbb{E} [\Vert \tilde{\mathbf{X}}_{t} - \mathbf{X}_{t} \Vert_{2}^{2}] + 2 \sqrt{
\mathbb{E} [\Vert \tilde{\mathbf{X}}_{t} - \mathbf{X}_{t} \Vert_{2}^{2}]
} \cdot \sqrt{
\mathbb{E} [\Vert \nabla f (\tilde{\mathbf{X}}_{k\eta}) - \nabla f(\tilde{\mathbf{X}}_{t}) \Vert_{2}^{2}]
}

\end{align}$$
Under smoothness,
$$\begin{align}

\mathbb{E} [\Vert \nabla f (\tilde{\mathbf{X}}_{k\eta}) - \nabla f(\tilde{\mathbf{X}}_{t}) \Vert_{2}^{2}]
&\le L^{2} \mathbb{E} [\Vert \tilde{\mathbf{X}}_{k\eta} - \tilde{\mathbf{X}}_{t} \Vert_{2}^{2}]
\\

\tilde{\mathbf{X}}_{t} - \tilde{\mathbf{X}}_{k\eta} &=
\underbrace{\int_{k\eta}^{t} \nabla f(\tilde{\mathbf{X}}_{s}) \mathrm{d}s }_{O(\eta \sqrt{d})}
+ \underbrace{\sqrt{2}\int_{k\eta}^{t}\sqrt{2}\mathrm{d}\mathbf{B}_s}_{O(\sqrt{\eta d})}

\end{align}$$
Due to, 
$$\begin{align}
\mathbb{E}[\Vert\text{First term}\Vert_{2}^{2}] &\le
(t-k\eta) \int_{k\eta}^{t} \mathbb{E}[
\Vert\nabla f(\tilde{\mathbf{X}}_{s})\Vert_{2}^{2} \mathrm{d}s
] \\&\le (t-k\eta) \int_{k\eta}^{t} L^{2} \mathbb{E}[
\Vert \tilde{\mathbf{X}}_{s} - \mathbf{X}^{\star} \Vert_{2}^{2}
] \mathrm{d}s
\\&= O(\eta^{2} d)

\\ \mathbb{E}[\Vert\text{Second term}\Vert_{2}^{2}] &=
2d(t-k\eta)
\\&= O(\eta d)
\end{align}$$
Substituting back, $\Phi_{t} = \mathbb{E}[\Vert\tilde{\mathbf{X}}_{t} - \mathbf{X}_{t}\Vert^{2}]$
$$\begin{align}
\frac{\mathrm{d}\Phi_{t}}{\mathrm{d}t} &\le
-\lambda\Phi_{t} + \sqrt{\Phi_{t}\cdot C\cdot d\eta}
\\&\le -\lambda \Phi_{t} + \frac{\lambda}{2} \Phi_{t} + \frac{2C}{\lambda} d\eta
\\&= -\frac{\lambda}{2} \Phi_{t} + C^{\prime}\eta d
\end{align}$$
Solve for recursion,
$$\Phi_{t} \le \exp\left(-\frac{\lambda t}{2}\right) \Phi_{0} + \frac{2C^{\prime}}{\lambda} \eta d \le \epsilon^{2}$$
We need $\eta \le \Theta(\frac{\epsilon^{2}}{d})$, $t \ge \frac{4}{\lambda} \log( \frac{1}{\epsilon} )$. Number of steps: $O( \frac{d}{\epsilon^{2}} \log(\frac{1}{\epsilon}) )$

**Theorem**. Under above parameter setup, we have
$$\mathcal{W}_{2}(\tilde{\pi}_{n}, \pi^{\star}) \le \epsilon$$
**Remark**. 
- We did not optimize dependence or condition number $\kappa = \frac{l}{\lambda}$. (may be improved)
- "Unadjusted Langevin Algorithm"

Faster convergence possible under Metropolis adjustment.
Brief description of Metropolis-Hastings:
- ("Reversible") Fact, if an MC satisfies $p(y|x) \pi(x) = p(x|y) \pi(y)$. Then $\pi$ is a stationary distribution.
- MH: Accept or reject proposal.
Let $p$ be the proposal transition probability. For each step, generate $Y_{k} \sim p(\cdot|X_{k})$.
Then, accept $Y_{k}$ to proceed with probability $min( 1, \frac{p(X_{k}|Y_{k}) \pi(Y_{k})}{p(Y_{k}|X_{k}) \pi(X_{k})} )$.
We get adjusted Markov Chain, which satisfies
$$\begin{align*}
q(y|x) \pi(x) &= q(x|y) \pi(y)
\end{align*}$$
$\Rightarrow$ MALA(Metropoli-adjusted Langevin Algorithm)
- With $O(d\log(\frac{1}{\epsilon}))$ iterations, we get $d_\mathrm{TV}(\tilde{\pi}_{n}^\mathrm{MALA}, \pi^{\star}) \le \epsilon$. (may be sensitive to $\eta$ e.t.c.)

### Underdamped Langevin
$$\begin{cases}
\mathrm{d}\mathbf{v}_{t} = -\gamma \mathbf{v}_{t}\mathrm{d}t - u \nabla f(\mathbf{x}_{t})\mathrm{d}t + \sqrt{2\gamma u}\mathrm{d}\mathbf{B}_{t} \\
\mathrm{d}\mathbf{x}_{t} = \mathbf{v}_{t} \mathrm{d}t
\end{cases}$$
Discretization, for $t \in [k\eta, (k+1)\eta)$
$$\begin{cases}
\mathrm{d}\tilde{\mathbf{v}}_{t} = -\gamma \tilde{\mathbf{v}}_{t}\mathrm{d}t - u \nabla f(\tilde{\mathbf{x}}_{k\eta})\mathrm{d}t + \sqrt{2\gamma u}\mathrm{d}\mathbf{B}_{t} \\ 

\mathrm{d}\tilde{\mathbf{x}}_{t} = \tilde{\mathbf{v}}_{t} \mathrm{d}t
\end{cases}$$
Ornstein-Uhlenbeck process:
Given $(\tilde{\mathbf{x}}_{k\eta}, \tilde{\mathbf{v}}_{k\eta})$, the conditional distribution of $(\tilde{\mathbf{x}}_{k\eta}, \tilde{\mathbf{v}}_{k\eta})$ is normal, with closed-form formulae for mean and variance.
Use this at update algo.

Let Lyapunov function
$$\Phi_{t} = \mathbb{E} \left[\left\Vert \begin{pmatrix} 1 & 1 \\ 0 & 1\end{pmatrix} \begin{pmatrix} \tilde{\mathbf{x}}_{t}-{\mathbf{x}}_{t} \\ \tilde{\mathbf{v}}_{t}-{\mathbf{v}}_{t}\end{pmatrix}\right\Vert_{2}^{2} \right]$$
Let $\mathbf{z}_{t} = \tilde{\mathbf{x}}_{t}-{\mathbf{x}}_{t}$, $\mathbf{y}_{t} =\tilde{\mathbf{v}}_{t}-{\mathbf{v}}_{t}$
$$\begin{align*}
\frac{\mathrm{d}\Phi_{t}}{\mathrm{d}t} &= 
2\mathbb{E}\left[
\begin{pmatrix}
\mathbf{z}_{t} + \mathbf{y}_{t} &  \mathbf{y}_{t} 
\end{pmatrix}
\begin{pmatrix}
(1-\gamma)\mathbf{y}_{t} - u \left(\nabla f(\tilde{\mathbf{x}}_{k\eta}) - \nabla f(\mathbf{x}_{t})\right) \\ -\gamma\mathbf{y}_{t}  - u \left(\nabla f(\tilde{\mathbf{x}}_{k\eta}) - \nabla f(\mathbf{x}_{t})\right)
\end{pmatrix}
\right]\\
&= -(\text{something nice}) + u \mathbb{E}\left[
\begin{pmatrix}
\mathbf{z}_{t} + \mathbf{y}_{t} &  \mathbf{y}_{t} 
\end{pmatrix}
\begin{pmatrix}
- \left(\nabla f(\tilde{\mathbf{x}}_{k\eta}) - \nabla f(\tilde{\mathbf{x}}_{t})\right) \\ - \left(\nabla f(\tilde{\mathbf{x}}_{k\eta}) - \nabla f(\tilde{\mathbf{x}}_{t})\right)
\end{pmatrix}
\right]\\
&\le -\frac{\lambda}{2L} \Phi_{t} + u \sqrt{\Phi_{t} \cdot \mathbb{E}[\Vert
\nabla f(\tilde{\mathbf{x}}_{k\eta}) - \nabla f(\tilde{\mathbf{x}}_{t})
\Vert^{2}]}\\
\end{align*}$$
Due to
$$\begin{align*}
\mathbb{E}[\Vert
\nabla f(\tilde{\mathbf{x}}_{k\eta}) - \nabla f(\tilde{\mathbf{x}}_{t})
\Vert^{2}] &\le L^{2} \mathbb{E}[\Vert
\tilde{\mathbf{x}}_{k\eta} - \tilde{\mathbf{x}}_{t}
\Vert^{2}]\\
\tilde{\mathbf{x}}_{t} &= \tilde{\mathbf{x}}_{k\eta} + \int_{\eta k}^{t} \tilde{\mathbf{v}}_{t} \mathrm{d}t
\end{align*}$$
So 
$$\begin{align*}
\mathbb{E}[\Vert
\tilde{\mathbf{x}}_{k\eta} - \tilde{\mathbf{x}}_{t}
\Vert^{2}] &\le 
\eta^{2} \max\limits_{k\eta\le t \le (k+1)\eta} \mathbb{E}[\Vert\tilde{\mathbf{v}}_{t}\Vert^{2}]
\end{align*}$$
Similar to Langevin Algorithm, $\mathbb{E}[\Vert\tilde{\mathbf{v}}_{t}\Vert^{2}] \le O(d)$
Finally, we get
$$\begin{align*}
\Phi_{t} &\le \exp\left(- \frac{\lambda}{2L} t\right)\Phi_{0} + O(\eta^{2}d)
\end{align*}$$
If we want $\mathcal{W}_{2} (\tilde{\pi}_{t}, \pi^{\star}) \le \epsilon$, we need $\eta \le O(\frac{\epsilon}{\sqrt{d}})$, $t \ge \Omega(\frac{L}{\lambda} \log(\frac{1}{\epsilon}))$
Iteration complexity $n \asymp \frac{\sqrt{d}}{\epsilon} \log(\frac{1}{\epsilon})$

**Remark**. some further improvements
- (Shen & Lee, 2019) Randomized midpoint, $O(d^{\frac{1}{3}})$
- (Mou et. al., 2019) High-order Langevin (Using integration orade, $O(d^{\frac{1}{4}})$
- (Song, Lee & Venpala, 2019) With "nice data" (Specialized to Bayesian logistic regression), $O(\mathrm{polylog}(d))$
- (Zhang, 2015) Randomized midpoint, $O(d^{\frac{1}{4}})$
Still open: $\mathrm{polylog}(1/\epsilon)$, sub-linear in $d$ for cold start.

**How about non-convex?**
For diffusion process
$$\begin{align*}
\mathrm{d}\mathbf{x}_{t} &= -\nabla f(\mathbf{x}_{t})\mathrm{d}t + \sqrt{2}\mathrm{d}\mathbf{B}_{t}\\
\mathrm{d}\tilde{\mathbf{x}}_{t} &= -\nabla f(\tilde{\mathbf{x}}_{k\eta})\mathrm{d}t + \sqrt{2}\mathrm{d}\mathbf{B}_{t}
\end{align*}$$
Idea 1: Still use synchronous coupling to estimate
$$\begin{align*}
\frac{\mathrm{d}}{\mathrm{d}t} \mathbb{E}[\Vert\tilde{\mathbf{x}}_{t} - \mathbf{x}_{t}\Vert^{2}] 
&\le -2\mathbb{E}[\langle \mathbf{x}_{t}-\tilde{\mathbf{x}}_{t},  \nabla f(\mathbf{x}_{t})-\nabla f(\tilde{\mathbf{x}}_{k\eta}) \rangle]\\
&\le 2L \cdot \mathbb{E} [\Vert \mathbf{x}_{t}-\tilde{\mathbf{x}}_{t}\Vert \cdot\Vert  \mathbf{x}_{t}-\tilde{\mathbf{x}}_{k\eta} \Vert] \\
&\le 2L\cdot \mathbb{E}[\Vert \mathbf{x}_{t}-\tilde{\mathbf{x}}_{t}\Vert^{2}] + 2L \mathbb{E}[\Vert \mathbf{x}_{t}-\tilde{\mathbf{x}}_{t}\Vert \Vert \tilde{\mathbf{x}}_{t}-\tilde{\mathbf{x}}_{k\eta}\Vert]\\
&\le 2L\cdot \mathbb{E}[\Vert \mathbf{x}_{t}-\tilde{\mathbf{x}}_{t}\Vert^{2}] + O(\eta d)
\end{align*}$$
Use Gronwall inequality, 
$$\begin{align*}
\mathbb{E}[\Vert\tilde{\mathbf{x}}_{t} - \mathbf{x}_{t}\Vert^{2}]  &\le O(\eta d)\cdot\exp(2Lt)
\end{align*}$$
This is unavailable for ODEs, but the noise may help!

**Solution 1**. pathwise KL divergence
**Radon-Nikodym derivative**. Let $\mathbb{P}^{(1)}$, $\mathbb{P}^{(2)}$ be two probability distribution on $\mathbf{X}$.
$\frac{\mathrm{d}\mathbb{P}^{(1)}}{\mathrm{d}\mathbb{P}^{(2)}}$ as a random variable, we have
$$\mathbb{E}\left[f(\mathbf{X}^{(2)}) \frac{\mathrm{d}\mathbb{P}^{(1)}}{\mathrm{d}\mathbb{P}^{(2)}}\right] = \mathbb{E}[f(\mathbf{X}^{(1)})]$$
Underlying idea: $p^{(1)}$, $p^{(2)}$ are densities, 
$$\frac{\mathrm{d}\mathbb{P}^{(1)}}{\mathrm{d}\mathbb{P}^{(2)}} = \frac{p^{(1)}}{p^{(2)}}(\mathbf{X}^{(2)})$$
where $X^{(2)} \sim \mathbb{P}^{(2)}$.

$$\mathcal{D}_\mathrm{KL}(\mathbb{P}^{(1)}\Vert\mathbb{P}^{(2)}) = -\mathbb{E}\left[ \log \frac{\mathrm{d}\mathbb{P}^{(2)}}{\mathrm{d}\mathbb{P}^{(1)}} \right]$$

**Definition**.
$\tilde{\mathbb{P}}_{[0, T]}$: Law of $(\tilde{\mathbf{X}}_{t}: t\in [0,T])$
${\mathbb{P}}_{[0, T]}$: Law of $({\mathbf{X}}_{t}: t\in [0,T])$

**Analogy**: discrete-time version.
Let
$$\begin{align*}
\mathbf{X}_{t+1}^{(1)}&= \mathbf{h}^{(1)}(\mathbf{X}^{(1)}_{1}, \cdots, \mathbf{X}^{(1)}_{t}) + \mathbf{\xi}_{t+1}\\
\mathbf{X}_{t+1}^{(2)}&= \mathbf{h}^{(2)}(\mathbf{X}^{(2)}_{1}, \cdots, \mathbf{X}^{(2)}_{t}) + \mathbf{\xi}_{t+1}
\end{align*}$$
where $\xi_{t} \sim \mathcal{N}(0, \mathbb{I}_{d})$.

$$\begin{align*}
P_{\mathbf{X}_{t+1}^{(1)}}(\mathbf{X}|\mathbf{X}^{(1)}_{1}, \cdots, \mathbf{X}^{(1)}_{t})
&= \frac{1}{\sqrt{2\pi}} \exp\left(-\frac{1}{2}\Vert\mathbf{X}-\mathbf{h}^{(1)}(\mathbf{X}^{(1)}_{1}, \cdots, \mathbf{X}^{(1)}_{t})\Vert^{2}\right)\\
P_{\mathbf{X}_{t+1}^{(2)}}(\mathbf{X}|\mathbf{X}^{(2)}_{1}, \cdots, \mathbf{X}^{(2)}_{t})
&= \frac{1}{\sqrt{2\pi}} \exp\left(-\frac{1}{2}\Vert\mathbf{X}-\mathbf{h}^{(1)}(\mathbf{X}^{(2)}_{1}, \cdots, \mathbf{X}^{(2)}_{t})\Vert^{2}\right)
\end{align*}$$
Then,
$$\begin{align*}
\frac{P_{\mathbf{X}_{t+1}^{(2)}}}{P_{\mathbf{X}_{t+1}^{(1)}}} &= 
\exp\left(\langle \mathbf{X},  \mathbf{h}^{(2)} - \mathbf{h}^{(1)}\rangle
- \frac{1}{2} \Vert\mathbf{h}^{(2)}\Vert^{2} + \frac{1}{2} \Vert\mathbf{h}^{(1)}\Vert^{2}\right) \\
&= \exp \left(\langle \mathbf{X}-\mathbf{h}^{(1)}, \mathbf{h}^{(2)}-\mathbf{h}^{(1)} \rangle - \frac{1}{2}\Vert \mathbf{h}^{(1)}-\mathbf{h}^{(2)} \Vert^{2}\right)

\end{align*}$$
Finally, 
$$\begin{align*}
\frac{\mathrm{d}\mathbb{P}^{(2)}}{\mathrm{d}\mathbb{P}^{(1)}}=
\exp(
\sum\limits_{i=1}^{n} \langle \xi_{i}, \mathbf{h}^{(2)}(\mathbf{X}^{(1)}_{1}, \cdots, \mathbf{X}^{(1)}_{i-1}) - \mathbf{h}^{(1)}(\mathbf{X}^{(1)}_{1}, \cdots, \mathbf{X}^{(1)}_{i-1}) \rangle \\- \frac{1}{2} \Vert \mathbf{h}^{(1)}(\mathbf{X}^{(1)}_{1}, \cdots, \mathbf{X}^{(1)}_{i-1}) - \mathbf{h}^{(2)}(\mathbf{X}^{(1)}_{1}, \cdots, \mathbf{X}^{(1)}_{i-1}) \Vert^{2}
)
\end{align*}$$

**Theorem**. (Girsanov) Suppose $\mathrm{d}\mathbf{X}_{t}^{(i)} = \mathbf{g}^{(i)}(\mathbf{X}^{(i)}_{[0,T]})\mathrm{d}t + \mathrm{d}\mathbf{B}_{t}$, $i \in \{1, 2\}$
Calculate, 
$$
\frac{\mathrm{d}\mathbb{P}_{[0,T]}^{(1)}}{\mathrm{d}\mathbb{P}_{[0,T]}^{(2)}} = \exp\left(
\int_{0}^{T}(\mathbf{g}^{(1)}(\mathbf{X}^{(2)}_{[0,T]})-\mathbf{g}^{(2)}(\mathbf{X}^{(2)}_{[0,T]}))^{\top}\mathrm{d}\mathbf{B}_{t} - \frac{1}{2}\int_{0}^{T} \Vert \mathbf{g}^{(1)}(\mathbf{X}^{(2)}_{[0,T]})-\mathbf{g}^{(2)}(\mathbf{X}^{(2)}_{[0,T]})\Vert^{2}\mathrm{d}t \right)
$$
Then, (under weak assumptions)
$$\begin{align*}
\mathcal{D}_\mathrm{KL} (\tilde{\mathbb{P}}_{[0,T]} \Vert \mathbb{P}_{[0,T]})
&=  -\mathbb{E}\left[ \log \frac{\mathrm{d}\mathbb{P}_{1}}{\mathrm{d}\mathbb{P}_{2}} \right] - \int_{0}^{T}\mathbb{E}[\Vert \nabla f(\mathbf{X}_{k\eta})-\nabla f(\mathbf{X}_{t}) \Vert^{2}]\mathrm{d}t\\
&\le L^{2}\int_{0}^{T} \underbrace{\mathbb{E}[\Vert \mathbf{X}_{t} - \mathbf{X}_{k\eta} \Vert^{2}] }_{\le O(d\eta)}\mathrm{d}t 
\end{align*}
$$
$$
\mathcal{D}_\mathrm{KL}(\hat{\pi}_{T}\Vert\pi_{T}) \le \mathcal{D}_\mathrm{KL} (\tilde{\mathbb{P}}_{[0,T]} \Vert \mathbb{P}_{[0,T]}) \le O(T\eta d)
$$
Pinsker+triangle inequality,
$$d_\mathrm{TV}(\hat{\pi}_{T}, \pi^{\star}) \le \exp\left(- \frac{T}{2C_\mathrm{LSI}}\right)+ O(\sqrt{\eta Td})$$
For $\epsilon$-close in TV, we need $\eta \lesssim \frac{\epsilon^{2}}{Td}$, $T \gtrsim C_\mathrm{LSI} \log(\frac{1}{\epsilon})$, Its complexity $n \asymp \frac{C_\mathrm{LSI}^{2}d}{\epsilon^{2}}\log(\frac{1}{\epsilon})$   
We get $O(\sqrt{\eta})$ numerical order, not tight! (compared to Euler method in ODE)

**Fokker-Planck equation method**. (Mou et. al., 2020)
$$\begin{align*}
\partial_{t}\pi_{t} &= \nabla\cdot(\pi_{t}\nabla f) + \Delta \pi_{t}
\\
\partial_{t}\tilde{\pi}_{t}
 &=  \nabla\cdot(\tilde{\pi}_{t}{\mathbb{E}[\nabla f(\tilde{\mathbf{x}}_{k\eta})|\tilde{\mathbf{x}}_{t}=\mathbf{x}]})
 + \Delta \hat{\pi}_{t}
\end{align*}
$$

# Lecture 5. Advanced topics in discretization and sampling, Score-based diffusion generative models

From last lecture, we have
$$\begin{align*}
\mathcal{D}_\mathrm{KL}(\hat{\mathbb{P}}_{[0, T]}\Vert \mathbb{P}_{[0,T]}) &\le O(\eta dT)
\end{align*}$$
Numerical order not tight enough.

Idea: compare $\hat{\pi}_{t}$ and $\pi_{t}$
By Fokker-Planck equation:
$$
\frac{\partial\pi_{t}}{\partial t} = \nabla\cdot (\pi_{t} \nabla f) + \Delta \pi_{t}
$$
And we have, 
$$\mathrm{d}\hat{\mathbf{x}}_{t} = -\nabla f(\hat{\mathbf{x}}_{k\eta})\mathrm{d}t + \sqrt{2}\mathrm{d}\mathbf{B}_{t}$$
Then,
$$\frac{\partial\hat{\pi}_{t}|_{k\eta}}{\partial t}
 = \nabla\cdot(\hat{\pi}_{t}|_{k\eta}\cdot\underbrace{\nabla f(\hat{\mathbf{x}}_{k\eta})}_{\text{seen as deterministic since we }})
 + \Delta \hat{\pi}_{t}|_{k\eta}
$$

From $\hat{\pi}_{t}|_{k\eta}$ to $\hat{\pi}_{t}$: integrate out $\hat{\mathbf{x}}_{k\eta}$,
$$
\frac{\partial\hat{\pi}_{t}(\mathbf{x})}{\partial t} = \nabla\cdot (\hat{\pi}_{t}(\mathbf{x}) \underbrace{\mathbb{E}\left[\nabla f(\hat{\mathbf{x}}_{k\eta})|\hat{\mathbf{x}}_{t}=\mathbf{x}\right]}_{=:\hat{\mathbf{b}}_{t}(\mathbf{x})}
)  + \Delta \hat{\pi}_{t}
$$
Let $\mathbf{b}(\mathbf{x}) := \nabla f(\mathbf{x})$ for simplicity,
$$\begin{align*}
\partial_{t}\hat{\pi}_{t} &= \nabla\cdot (\hat{\pi}_{t} \hat{\mathbf{b}}_{t}) + \Delta \hat{\pi}_{t}\\
\partial_{t} \pi_{t} &= \nabla\cdot (\pi_{t} \mathbf{b}) + \Delta \pi_{t}
\end{align*}$$
Then, we calculate,
$$\begin{align*}
\frac{\mathrm{d}}{\mathrm{d}t}\mathcal{D}_\mathrm{KL}(\hat{\pi}_{t}\Vert\pi_{t})
&= \int \frac{\partial}{\partial t}\left(\hat{\pi}_{t}\log \frac{\hat{\pi}_{t}}{\pi_{t}} \right)\mathrm{d}\mathbf{x}\\

&= \int (\nabla\cdot (\hat{\pi}_{t} \hat{\mathbf{b}}_{t}) + \Delta \hat{\pi}_{t}) \log \frac{\hat{\pi}_{t}}{\pi_{t}} \mathrm{d}\mathbf{x} + {\int \pi_{t} 
\frac{\partial}{\partial t}\left( \frac{\hat{\pi}_{t}}{\pi_{t}}\right) \mathrm{d}\mathbf{x}} \\

&= \int (\nabla\cdot (\hat{\pi}_{t} \hat{\mathbf{b}}_{t}) + \Delta \hat{\pi}_{t}) \log \frac{\hat{\pi}_{t}}{\pi_{t}} \mathrm{d}\mathbf{x} +
\int  \pi_{t} \frac{\partial_{t}\hat{\pi}_{t}\pi _{t} - \hat{\pi}_{t}\partial_{t}\pi _{t}}{\pi_{t}^{2}} \mathrm{d}\mathbf{x}\\

&= \int\langle \mathbf{b}-\hat{\mathbf{b}}_{t}, \nabla\log \frac{\hat{\pi}_{t}}{\pi_{t}} \rangle \hat{\pi}_{t} \mathrm{d}\mathbf{x} - 
\int \Vert \nabla\log \frac{\hat{\pi}_{t}}{\pi_{t}} \Vert^{2}\hat{\pi}_{t}\mathrm{d}\mathbf{x}\\

&\le \int \Vert \mathbf{b}_{t}(\mathbf{x})-\hat{\mathbf{b}}_{t}(\mathbf{x})\Vert^{2}\hat{\pi}_{t}(\mathbf{x}) \mathrm{d}\mathbf{x}
\end{align*}$$
Previously, we have, $\mathbb{E}[\Vert \mathbf{b}(\hat{\mathbf{x}}_{t})-\hat{\mathbf{b}}(\hat{\mathbf{x}}_{k\eta})\Vert^{2}]$
Now we get, 
$$
\mathbb{E}[\Vert \mathbf{b}(\hat{\mathbf{x}}_{t})-
\mathbb{E}[\hat{\mathbf{b}}(\hat{\mathbf{x}}_{k\eta})|\hat{\mathbf{x}}_{t}]\Vert^{2}]
$$
**Is it better**?

Conceptual example: two extremes
- If $\hat{\mathbf{x}}_{k\eta}$ is deterministic, $\mathbb{E}[\Vert \mathbf{b}-\hat{\mathbf{b}}_{t} \Vert^{2}] = \Theta(\eta)$.
- If the density of $\hat{\mathbf{x}}_{k\eta}$ is "uniform", $\mathbb{E}[\Vert \mathbf{b}-\hat{\mathbf{b}}_{t} \Vert^{2}] = \Theta(\eta) \le O(\eta^{2})$ in the "best case".

Analysis based on this intuition:
**Step 1**. linear approximate to b.
$$\begin{align*}
\mathbf{b}(\hat{\mathbf{x}}_{k\eta}) &= \mathbf{b}(\hat{\mathbf{x}}_{t}) + \nabla\cdot\mathbf{b}(\hat{\mathbf{x}}_{t}) (\hat{\mathbf{x}}_{k\eta} - \hat{\mathbf{x}}_{t}) + O(\eta^{2})
\end{align*}$$
Only need to analyze (Condition on $\hat{\mathbf{x}}_{t}=\mathbf{x}$)
$$\begin{align*}
\mathbb{E}[\hat{\mathbf{x}}_{k\eta} | \hat{\mathbf{x}}_{t}] - \hat{\mathbf{x}}_{t}
&= \int \frac{\hat{\pi}_{k\eta}(\mathbf{y})\cdot\hat{p}_{t|k\eta}(\mathbf{x}|\mathbf{y})}{\hat{\pi}_{t}(\mathbf{x})} (\mathbf{y} - \mathbf{x})\mathrm{d}\mathbf{y}
\end{align*}$$
where $\hat{p}_{t|k\eta} \sim \mathcal{N}(\mathbf{y}-\eta b(\mathbf{y}), 2\eta \mathbb{I}_{d})$ density evaluated at $\mathbf{x}$.
Then, 
$$\begin{align*}
\mathbb{E}[\hat{\mathbf{x}}_{k\eta} | \hat{\mathbf{x}}_{t}] - \hat{\mathbf{x}}_{t}
&\approx \int \frac{\hat{\pi}_{k\eta}(\mathbf{y})\cdot\nabla_{y}\hat{p}_{t|k\eta}(\mathbf{x}|\mathbf{y}) }{\hat{\pi}_{t}(\mathbf{x})} \mathrm{d}\mathbf{y}
\end{align*}$$
Then,
$$\begin{align*}
\mathbb{E} [\Vert \mathbb{E}[\hat{\mathbf{x}}_{k\eta} | \hat{\mathbf{x}}_{t}] - \hat{\mathbf{x}}_{t}\Vert^{2}] &\le \eta^{2}\int\hat{\pi}_{k\eta}\Vert \nabla\log\hat{\pi}_{k\eta} \Vert^{2} \mathrm{d}\mathbf{x} + O(\eta^{2})
\end{align*}$$
**Intuition**: 
$$\hat{\pi}_{k\eta} 
\xrightarrow{\mathbf{x} \mapsto \mathbf{x}-\eta \mathbf{b}(\mathbf{x})}
\text{increase FI} \xrightarrow{\text{add }\mathcal{N}(0, \eta\mathbb{I}_{d})}
\text{decrease FI} \rightarrow \hat{\pi}_{(k+1)\eta}
$$
Then we conclude, 
$$\mathcal{D}_\mathrm{KL}(\hat{\pi}_{t}\Vert\pi_{t}) \le O(\eta^{2}T)$$
Wang and Li (2024). Extension to general diffusion

## Score-based generative models

**Goal**: Learn $p^{\star}$ from $\mathbf{x}_{1}, \mathbf{x}_{2}, \cdots, \mathbf{x}_{n} \sim p^{\star}$

**Idea 1**: Learn $\hat{\mathbf{s}}(\mathbf{x})\approx\nabla\log p^{\star}(\mathbf{x})$. Run diffusion process $\mathrm{d}\hat{\mathbf{x}}_{t}=-\hat{\mathbf{s}}(\mathbf{x}_{t}) \mathrm{d}t + \sqrt{2}\mathrm{d}\mathbf{B}_{t}$ (and its numerical simulation)
**Problem**: How to learn $\nabla\log p^{\star}(\mathbf{x})$? 
In regression problems, we learn $f^{\star}$ from $\mathbf{y}_{i} = \mathbf{f}(\mathbf{x}_{i}) + \mathbf{\epsilon}_{i}$, $\mathbb{E}[\mathbf{y}|\mathbf{x}] = \mathbf{f}(\mathbf{x})$, $\text{loss} = \mathbb{E}[\Vert \mathbf{Y}-\mathbf{f}(\mathbf{X}) \Vert^{2}]$.
Empirically, $\text{loss} = \frac{1}{n} \sum\limits_{i=1}^{n}(\mathbf{y}_{i} - \mathbf{f}(\mathbf{x}_{i}))^{2}$
In score-based generative models, if we define
$$\begin{align*}
\rm{loss}(\mathbf{s})&= \mathbb{E}[\Vert \nabla\log p^{\star}(\mathbf{X}) - \mathbf{s(\mathbf{X})} \Vert^{2}]\\
&= \underbrace{\mathbb{E}[\Vert\mathbf{s}(\mathbf{X})\Vert^{2}]}_{\text{easy to compute}} - 2\mathbb{E}[\langle \mathbf{s}(\mathbf{X}), \nabla \log p^{\star}(\mathbf{X}) \rangle] + \underbrace{\mathbb{E}[\Vert \nabla \log p^{\star}(\mathbf{X}) \Vert^{2}]}_{\text{independend of } \mathbf{s}}
\end{align*}$$
For the second term, 
$$\begin{align*}
2\mathbb{E}[\langle \mathbf{s}(\mathbf{X}), \nabla \log p^{\star}(\mathbf{X}) \rangle] &= 
\int \mathbf{s}(\mathbf{x})^{\top} \nabla\log p^{\star}(\mathbf{x}) p^{\star}(\mathbf{x}) \mathrm{d}\mathbf{x}\\
&= \int \mathbf{s}(\mathbf{x})^{\top} \nabla p^{\star}(\mathbf{x}) \mathrm{d}\mathbf{x}\\
&= -\int(\nabla\cdot \mathbf{s}(\mathbf{x}))p^{\star}(\mathbf{x})\mathrm{d}\mathbf{x}
\end{align*}$$
So we have, 
$$\mathrm{loss}(\mathbf{s}) = \mathbf{E}[\Vert\mathbf{s}(\mathbf{X})\Vert^{2} + 2(\nabla\cdot\mathbf{s}(\mathbf{x}))] + \text{something independent of } \mathbf{s}$$
Then, 
$$\text{empirical loss} = \frac{1}{n} \sum\limits_{i=1}^{n}(\Vert\mathbf{s}(\mathbf{x}_{i})\Vert^{2} + 2\nabla\cdot\mathbf{s}(\mathbf{x}_{i}))$$
**e.g.** If we know $s^{\star} = \nabla\log p^{\star} \in \mathcal{F}$, $\mathcal{F}$ is convex. We can solve $\hat{\mathbf{s}}$ using convex optimization.

Performance guarantees?
**e.g.** $\mathbb{E}[\Vert \nabla\log p^{\star}(\mathbf{X})-\mathbf{s}(\mathbf{X})\Vert^{2}] \le \epsilon_{\text{score}}^{2}$
$$
\mathcal{D}_\mathrm{KL}(\mathbb{P}_{[0, T]}^{\star} \Vert \hat{\mathbb{P}}_{[0,T]})
\le T\epsilon^{2}_{\text{score}} + \text{discretization error}\le O(\eta T d)
$$

**e.g.** $\mathbf{s}(\mathbf{x}) = \nabla \log q(\mathbf{x})$, $q \in \mathcal{Q}$
$$
I(p^{\star}\Vert\hat{q}) = \mathbb{E}_{p^{\star}}[\Vert \mathbf{s}(\mathbf{X})-\nabla\log p^{\star}(\mathbf{X})\Vert^{2}]
$$



