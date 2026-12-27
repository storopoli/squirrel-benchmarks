# Third-party material

The MIT licence in [`LICENSE`](LICENSE) covers our own work. Three files are derived from Stan programs in
[posteriordb](https://github.com/stan-dev/posteriordb), and the BSD 3-Clause licence below applies to them as well:
`turing/models.jl`, which has Turing versions of 60 programs, `estimator/exact.jl`, which builds the same design
matrices as some of them, and `estimator/heldout_exact.jl`, which has the log densities of `dogs_log` and `Survey_model`.

`fetch.py` downloads the Stan programs, the data and the reference draws from posteriordb at commit
`91027f9cdd13b7e76283fec3f2898f59d4b83ec4`. They are not in this repository, and neither are Stan, BridgeStan, Turing and
Mathlib, which have their own licences.

posteriordb marks all of these programs as BSD 3-Clause. Some of them come from other repositories, which have the same licence
and these copyright notices:

- Copyright (c) 2016, Hiroki Itô: `GLMM1_model`, `GLMM_Poisson_model` and `GLM_Binomial_model`, from
  [example-models/BPA](https://github.com/stan-dev/example-models/tree/master/BPA)
- Copyright (c) 2017, Stan: `arK`, `arma11`, `garch11`, `gp_pois_regr`, `gp_regr`, `irt_2pl` and `low_dim_gauss_mix`, from
  [stat_comp_benchmarks](https://github.com/stan-dev/stat_comp_benchmarks)
- Copyright (c) 2014, Stan: `diamonds` and `kilpisjarvi`, from
  [cmdstan-warmup](https://github.com/bbbales2/cmdstan-warmup)

The licence of posteriordb:

> BSD 3-Clause License
>
> Copyright (c) 2011-2024, Stan Developers and their Assignees
> All rights reserved.
>
> Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
>
> * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
>
> * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
>
> * Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

If you use the posteriors, cite posteriordb:

> Magnusson, M., Torgander, J., Bürkner, P.-C., Zhang, L., Carpenter, B., Vehtari, A.: posteriordb: testing, benchmarking and
> developing Bayesian inference algorithms. In: Proceedings of the 28th International Conference on Artificial Intelligence
> and Statistics, PMLR 258, pp. 1198–1206 (2025)
