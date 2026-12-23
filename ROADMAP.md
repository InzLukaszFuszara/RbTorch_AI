# Plan wydań i kamienie milowe

**Cel 2.0 to 100% publicznych funkcji i przeciążeń PyTorch C++ API w LibTorch 2.8.0.**
Wersja 1.0 rozpoczęła [audyt](audit/README.md), a 1.1 dodała natywną kompilację
na Windows x64. [Plan 1.2–2.0](#plan-pokrycia-api) rozdziela dalsze prace
i określa, kiedy można potwierdzić pełną zgodność.
[Plan 2.1–2.6](#plan-aktualizacji-do-libtorch-215-2126) przenosi gem na LibTorch 2.15.0.
[Plan 2.7–2.10](#plan-zgodności-z-numo-i-polars-27210) dodaje wymianę danych z Numo::NArray i Ruby Polars.
[Plan 2.12–2.15](#plan-wydajności-212215) przyspiesza działanie gema.

## Kamienie milowe


Wersja 0.1.0 korzysta z LibTorch 2.8.0 CPU. Tabela łączy 1480 wpisów cpp:function
z [indeksu Sphinx main](https://docs.pytorch.org/cppdocs/objects.inv) oraz nazwy
z nagłówków ATen/ops i ATen/core/TensorBody.h wersji 2.8.0.
Indeks main jest ruchomy. Część nazw właścicieli odtworzono z kontekstu strony.
Wiersze grupują przeciążenia. Liczby oznaczają nazwy w etapie, nie procent zgodności.
Metody 0.1 powtarzają się tam, gdzie trzeba sprawdzić pełny zestaw wariantów.
Wersja 0.9 rozróżnia wiązania natywne i adaptery zgodne z nagłówkami LibTorch 2.8.

| Milestone | Zakres | Liczba nazw w 0.x lub stan etapu |
|---|---|---:|
| 0.1 | Tensor CPU i podstawowe obliczenia | 39 |
| 0.2 | Fabryki i funkcje ATen | 1022 |
| 0.3 | Metody Tensor, mutacje i warianty out | 2255 |
| 0.4 | Typy c10 i autograd | 140 |
| 0.5 | Funkcje sieci neuronowych | 100 |
| 0.6 | Moduły NN i opcje | 424 |
| 0.7 | Dane i optymalizatory | 178 |
| 0.8 | Serializacja i akceleratory | 95 |
| 0.9 | Pozostałe API, rejestracja i ABI stabilne | 184 |
| 1.0 | Inwentarz sygnatur i pierwsze porównania z C++ | 1.0.0.pre.4 |
| 1.1 | Natywna kompilacja i instalacja gema na Windows x64 bez WSL | 1.1.0 |
| 1.2 | Ustalenie pełnej listy publicznych sygnatur i konfiguracji | 7 profili, trwa weryfikacja pozostałych konfiguracji |
| 1.3 | c10, typy wartości, pamięć i konwersje | 1.3.0 — 3638/3638 dopasowań, trwa weryfikacja semantyki |
| 1.4 | ATen, Tensor, fabryki i operatory | 1.4.0 — 8819/8819 kandydatów, trwa weryfikacja semantyki |
| 1.5 | Autograd i sterowanie wykonaniem | 1.5.0 — 431/431 ID, 54/54 zgodnych z C++ |
| 1.6 | torch::nn, opcje i funkcje sieci neuronowych | 1.6.0 — 2539/2539 ID, 316/316 zgodnych z C++ |
| 1.7 | Optymalizatory, harmonogramy i dane | 1.7.0 — 565/565 ID, 57/57 zgodnych z C++ |
| 1.8 | TorchScript, serializacja i wymiana modeli | 1.8.0 — 1480/1480 ID, 28/28 zgodnych z C++ |
| 1.9 | Rozszerzenia, pozostałe API oraz weryfikacja sprzętowa | 1.9.0 — 1254/1268 ID (od 2.0.0: 9 ID internal), 15/15 zgodnych z C++; GPU i Windows: brak sprzętu |
| 2.0 | Końcowy audyt wszystkich obszarów i konfiguracji | 2.0.0 — 18726/18740 ID ze ścieżką Ruby; 100% niepotwierdzone, [znane ograniczenia](#stan-wydania-200) |
| 2.1 | Narzędzia aktualizacji LibTorch i pomiar 2.8.0 → 2.15.0 | ukończony: 783 dodane, 129 zmienione, 679 usunięte ID |
| 2.2 | Kompilacja i ładowanie z LibTorch 2.15 CPU (C++20) | 2.2.0 — 0 błędów kompilacji, 0 symboli bez eksportu, 152 metody Ruby usunięte, testy CPU przechodzą |
| 2.3 | Zakres publicznego API 2.15 | 2.3.0 — 18899 publicznych ID, 17886 z wiązaniem z 2.0.0 |
| 2.4 | c10 i ATen na 2.15 | 2.4.0 — c10 3639/3639 i ATen 8668/8668 ID; 125 nowych lub zmienionych ID bez testu |
| 2.5 | Autograd, torch::nn, trening i TorchScript na 2.15 | 2.5.0 — 467, 2528, 565 i 1492 ID, komplet; referencje C++ zgodne |
| 2.6 | Rozszerzenia, konfiguracje i wydanie na 2.15 | 2.6.0 — 1525/1540 ID, razem 18884/18899; 15 ID XPU otwarte, GPU i Windows: brak sprzętu |
| 2.7 | Numo::NArray: konwersja z kopią | 2.7.0 — 13 typów w obie strony, poza licznikiem API PyTorch |
| 2.8 | Numo::NArray: wspólna pamięć i dane treningowe | 2.8.0 — współdzielenie w obie strony, `NumoDataset`, 0 błędów pamięci w Valgrind |
| 2.9 | Polars: Series i DataFrame przez Arrow | 2.9.0 — 12 typów w obie strony, braki danych, `Polars::Array`, 0 błędów pamięci w Valgrind |
| 2.10 | Polars w treningu | 2.10.0 — `PolarsDataset`, `PolarsBatches`, kody kategorii i czas, 2 przykłady |
| 2.10.1 | Podklasy Ruby modułów `nn` | 2.10.1 — podklasy `Nn::Module` i gotowych warstw; bez `clone` i `replicate` |
| 2.10.2 | Windows, Ruby 3.1–4.0 i CI | 2.10.2 — MSVC z LibTorch 2.15, CI na Ubuntu, Windows i Wine |
| 2.11 | Wymiana bajtów | 2.11.0 — `from_bytes` i `to_bytes` dla mostu ROS 2 |
| 2.12 | Kompilacja, dyspozytor i pamięć | 2.12.0 — operatory na małych tensorach 3–10 razy szybsze, pamięć w pętli 4,3 → 0,2 GB |
| 2.13 | Obliczenia bez GVL | planowane |
| 2.14 | Szybsze partie danych | planowane |
| 2.15 | Wcześniejsze zwalnianie pamięci i krótsza budowa | planowane |

Dla nowego kodu każdy etap wymaga testów zgodności, RDoc, RuboCop i instalacji z gema.
Wersje 1.2–1.9 mają kryteria odbioru dla swoich obszarów. Wynik globalny
wyliczamy po zatwierdzeniu zakresu w 1.2.

W kolumnie Ruby kropka oznacza wywołanie na module lub klasie, a # na instancji.

## 0.1 — Tensor CPU i podstawowe obliczenia (zaimplementowano zakres z README)

| PyTorch C++ | Ruby |
|---|---|
| `at::Tensor::abs` | `RbTorchAI::Tensor#abs` |
| `at::Tensor::add` | `RbTorchAI::Tensor#add` |
| `at::Tensor::ceil` | `RbTorchAI::Tensor#ceil` |
| `at::Tensor::clone` | `RbTorchAI::Tensor#clone` |
| `at::Tensor::cos` | `RbTorchAI::Tensor#cos` |
| `at::Tensor::detach` | `RbTorchAI::Tensor#detach` |
| `at::Tensor::div` | `RbTorchAI::Tensor#div` |
| `at::Tensor::exp` | `RbTorchAI::Tensor#exp` |
| `at::Tensor::flatten` | `RbTorchAI::Tensor#flatten` |
| `at::Tensor::floor` | `RbTorchAI::Tensor#floor` |
| `at::Tensor::item` | `RbTorchAI::Tensor#item` |
| `at::Tensor::log` | `RbTorchAI::Tensor#log` |
| `at::Tensor::matmul` | `RbTorchAI::Tensor#matmul` |
| `at::Tensor::max` | `RbTorchAI::Tensor#max` |
| `at::Tensor::maximum` | `RbTorchAI::Tensor#maximum` |
| `at::Tensor::mean` | `RbTorchAI::Tensor#mean` |
| `at::Tensor::min` | `RbTorchAI::Tensor#min` |
| `at::Tensor::minimum` | `RbTorchAI::Tensor#minimum` |
| `at::Tensor::mul` | `RbTorchAI::Tensor#mul` |
| `at::Tensor::neg` | `RbTorchAI::Tensor#neg` |
| `at::Tensor::pow` | `RbTorchAI::Tensor#pow` |
| `at::Tensor::prod` | `RbTorchAI::Tensor#prod` |
| `at::Tensor::reciprocal` | `RbTorchAI::Tensor#reciprocal` |
| `at::Tensor::relu` | `RbTorchAI::Tensor#relu` |
| `at::Tensor::round` | `RbTorchAI::Tensor#round` |
| `at::Tensor::rsqrt` | `RbTorchAI::Tensor#rsqrt` |
| `at::Tensor::sigmoid` | `RbTorchAI::Tensor#sigmoid` |
| `at::Tensor::sign` | `RbTorchAI::Tensor#sign` |
| `at::Tensor::sin` | `RbTorchAI::Tensor#sin` |
| `at::Tensor::sizes` | `RbTorchAI::Tensor#sizes` |
| `at::Tensor::sqrt` | `RbTorchAI::Tensor#sqrt` |
| `at::Tensor::square` | `RbTorchAI::Tensor#square` |
| `at::Tensor::squeeze` | `RbTorchAI::Tensor#squeeze` |
| `at::Tensor::sub` | `RbTorchAI::Tensor#sub` |
| `at::Tensor::sum` | `RbTorchAI::Tensor#sum` |
| `at::Tensor::tan` | `RbTorchAI::Tensor#tan` |
| `at::Tensor::tanh` | `RbTorchAI::Tensor#tanh` |
| `at::ones` | `RbTorchAI.ones` |
| `at::zeros` | `RbTorchAI.zeros` |

## 0.2 — Fabryki i funkcje ATen (0.2.0)

Zarejestrowano 1022 nazwy, w tym 1020 przez dispatcher LibTorch i dwie funkcje
buforów. Test porównuje listę metod z poniższą tabelą. Testy numeryczne obejmują
wybrane operacje CPU. Ograniczenia konwersji i przeciążeń opisano w [README](README.md).
Pełny audyt sygnatur pozostaje warunkiem wydania 2.0.

| PyTorch C++ | Ruby |
|---|---|
| `at::abs` | `RbTorchAI.abs` |
| `at::absolute` | `RbTorchAI.absolute` |
| `at::acos` | `RbTorchAI.acos` |
| `at::acosh` | `RbTorchAI.acosh` |
| `at::adaptive_avg_pool1d` | `RbTorchAI.adaptive_avg_pool1d` |
| `at::adaptive_avg_pool2d` | `RbTorchAI.adaptive_avg_pool2d` |
| `at::adaptive_avg_pool2d_symint` | `RbTorchAI.adaptive_avg_pool2d_symint` |
| `at::adaptive_avg_pool3d` | `RbTorchAI.adaptive_avg_pool3d` |
| `at::adaptive_avg_pool3d_symint` | `RbTorchAI.adaptive_avg_pool3d_symint` |
| `at::adaptive_max_pool1d` | `RbTorchAI.adaptive_max_pool1d` |
| `at::adaptive_max_pool2d` | `RbTorchAI.adaptive_max_pool2d` |
| `at::adaptive_max_pool2d_backward` | `RbTorchAI.adaptive_max_pool2d_backward` |
| `at::adaptive_max_pool3d` | `RbTorchAI.adaptive_max_pool3d` |
| `at::adaptive_max_pool3d_backward` | `RbTorchAI.adaptive_max_pool3d_backward` |
| `at::add` | `RbTorchAI.add` |
| `at::addbmm` | `RbTorchAI.addbmm` |
| `at::addcdiv` | `RbTorchAI.addcdiv` |
| `at::addcmul` | `RbTorchAI.addcmul` |
| `at::addmm` | `RbTorchAI.addmm` |
| `at::addmv` | `RbTorchAI.addmv` |
| `at::addr` | `RbTorchAI.addr` |
| `at::adjoint` | `RbTorchAI.adjoint` |
| `at::affine_grid_generator` | `RbTorchAI.affine_grid_generator` |
| `at::affine_grid_generator_backward` | `RbTorchAI.affine_grid_generator_backward` |
| `at::affine_grid_generator_backward_symint` | `RbTorchAI.affine_grid_generator_backward_symint` |
| `at::affine_grid_generator_symint` | `RbTorchAI.affine_grid_generator_symint` |
| `at::alias` | `RbTorchAI.alias` |
| `at::alias_copy` | `RbTorchAI.alias_copy` |
| `at::align_tensors` | `RbTorchAI.align_tensors` |
| `at::all` | `RbTorchAI.all` |
| `at::allclose` | `RbTorchAI.allclose` |
| `at::alpha_dropout` | `RbTorchAI.alpha_dropout` |
| `at::amax` | `RbTorchAI.amax` |
| `at::amin` | `RbTorchAI.amin` |
| `at::aminmax` | `RbTorchAI.aminmax` |
| `at::angle` | `RbTorchAI.angle` |
| `at::any` | `RbTorchAI.any` |
| `at::arange` | `RbTorchAI.arange` |
| `at::arccos` | `RbTorchAI.arccos` |
| `at::arccosh` | `RbTorchAI.arccosh` |
| `at::arcsin` | `RbTorchAI.arcsin` |
| `at::arcsinh` | `RbTorchAI.arcsinh` |
| `at::arctan` | `RbTorchAI.arctan` |
| `at::arctan2` | `RbTorchAI.arctan2` |
| `at::arctanh` | `RbTorchAI.arctanh` |
| `at::argmax` | `RbTorchAI.argmax` |
| `at::argmin` | `RbTorchAI.argmin` |
| `at::argsort` | `RbTorchAI.argsort` |
| `at::argwhere` | `RbTorchAI.argwhere` |
| `at::as_strided` | `RbTorchAI.as_strided` |
| `at::as_strided__symint` | `RbTorchAI.as_strided__symint` |
| `at::as_strided_copy` | `RbTorchAI.as_strided_copy` |
| `at::as_strided_copy_symint` | `RbTorchAI.as_strided_copy_symint` |
| `at::as_strided_scatter` | `RbTorchAI.as_strided_scatter` |
| `at::as_strided_scatter_symint` | `RbTorchAI.as_strided_scatter_symint` |
| `at::as_strided_symint` | `RbTorchAI.as_strided_symint` |
| `at::asin` | `RbTorchAI.asin` |
| `at::asinh` | `RbTorchAI.asinh` |
| `at::atan` | `RbTorchAI.atan` |
| `at::atan2` | `RbTorchAI.atan2` |
| `at::atanh` | `RbTorchAI.atanh` |
| `at::atleast_1d` | `RbTorchAI.atleast_1d` |
| `at::atleast_2d` | `RbTorchAI.atleast_2d` |
| `at::atleast_3d` | `RbTorchAI.atleast_3d` |
| `at::avg_pool1d` | `RbTorchAI.avg_pool1d` |
| `at::avg_pool2d` | `RbTorchAI.avg_pool2d` |
| `at::avg_pool2d_backward` | `RbTorchAI.avg_pool2d_backward` |
| `at::avg_pool3d` | `RbTorchAI.avg_pool3d` |
| `at::avg_pool3d_backward` | `RbTorchAI.avg_pool3d_backward` |
| `at::baddbmm` | `RbTorchAI.baddbmm` |
| `at::bartlett_window` | `RbTorchAI.bartlett_window` |
| `at::batch_norm` | `RbTorchAI.batch_norm` |
| `at::batch_norm_backward` | `RbTorchAI.batch_norm_backward` |
| `at::batch_norm_backward_elemt` | `RbTorchAI.batch_norm_backward_elemt` |
| `at::batch_norm_backward_reduce` | `RbTorchAI.batch_norm_backward_reduce` |
| `at::batch_norm_elemt` | `RbTorchAI.batch_norm_elemt` |
| `at::batch_norm_gather_stats` | `RbTorchAI.batch_norm_gather_stats` |
| `at::batch_norm_gather_stats_with_counts` | `RbTorchAI.batch_norm_gather_stats_with_counts` |
| `at::batch_norm_stats` | `RbTorchAI.batch_norm_stats` |
| `at::batch_norm_update_stats` | `RbTorchAI.batch_norm_update_stats` |
| `at::bernoulli` | `RbTorchAI.bernoulli` |
| `at::bilinear` | `RbTorchAI.bilinear` |
| `at::binary_cross_entropy` | `RbTorchAI.binary_cross_entropy` |
| `at::binary_cross_entropy_backward` | `RbTorchAI.binary_cross_entropy_backward` |
| `at::binary_cross_entropy_with_logits` | `RbTorchAI.binary_cross_entropy_with_logits` |
| `at::bincount` | `RbTorchAI.bincount` |
| `at::bincount_symint` | `RbTorchAI.bincount_symint` |
| `at::binomial` | `RbTorchAI.binomial` |
| `at::bitwise_and` | `RbTorchAI.bitwise_and` |
| `at::bitwise_left_shift` | `RbTorchAI.bitwise_left_shift` |
| `at::bitwise_not` | `RbTorchAI.bitwise_not` |
| `at::bitwise_or` | `RbTorchAI.bitwise_or` |
| `at::bitwise_right_shift` | `RbTorchAI.bitwise_right_shift` |
| `at::bitwise_xor` | `RbTorchAI.bitwise_xor` |
| `at::blackman_window` | `RbTorchAI.blackman_window` |
| `at::block_diag` | `RbTorchAI.block_diag` |
| `at::bmm` | `RbTorchAI.bmm` |
| `at::broadcast_tensors` | `RbTorchAI.broadcast_tensors` |
| `at::broadcast_to` | `RbTorchAI.broadcast_to` |
| `at::broadcast_to_symint` | `RbTorchAI.broadcast_to_symint` |
| `at::bucketize` | `RbTorchAI.bucketize` |
| `at::can_cast` | `RbTorchAI.can_cast` |
| `at::cartesian_prod` | `RbTorchAI.cartesian_prod` |
| `at::cat` | `RbTorchAI.cat` |
| `at::cauchy` | `RbTorchAI.cauchy` |
| `at::ccol_indices_copy` | `RbTorchAI.ccol_indices_copy` |
| `at::cdist` | `RbTorchAI.cdist` |
| `at::ceil` | `RbTorchAI.ceil` |
| `at::celu` | `RbTorchAI.celu` |
| `at::chain_matmul` | `RbTorchAI.chain_matmul` |
| `at::channel_shuffle` | `RbTorchAI.channel_shuffle` |
| `at::channel_shuffle_symint` | `RbTorchAI.channel_shuffle_symint` |
| `at::cholesky` | `RbTorchAI.cholesky` |
| `at::cholesky_inverse` | `RbTorchAI.cholesky_inverse` |
| `at::cholesky_solve` | `RbTorchAI.cholesky_solve` |
| `at::choose_qparams_optimized` | `RbTorchAI.choose_qparams_optimized` |
| `at::chunk` | `RbTorchAI.chunk` |
| `at::clamp` | `RbTorchAI.clamp` |
| `at::clamp_max` | `RbTorchAI.clamp_max` |
| `at::clamp_min` | `RbTorchAI.clamp_min` |
| `at::clip` | `RbTorchAI.clip` |
| `at::clone` | `RbTorchAI.clone` |
| `at::col2im` | `RbTorchAI.col2im` |
| `at::col2im_symint` | `RbTorchAI.col2im_symint` |
| `at::col_indices_copy` | `RbTorchAI.col_indices_copy` |
| `at::column_stack` | `RbTorchAI.column_stack` |
| `at::combinations` | `RbTorchAI.combinations` |
| `at::complex` | `RbTorchAI.complex` |
| `at::concat` | `RbTorchAI.concat` |
| `at::concatenate` | `RbTorchAI.concatenate` |
| `at::conj_physical` | `RbTorchAI.conj_physical` |
| `at::constant_pad_nd` | `RbTorchAI.constant_pad_nd` |
| `at::constant_pad_nd_symint` | `RbTorchAI.constant_pad_nd_symint` |
| `at::conv1d` | `RbTorchAI.conv1d` |
| `at::conv1d_symint` | `RbTorchAI.conv1d_symint` |
| `at::conv2d` | `RbTorchAI.conv2d` |
| `at::conv2d_symint` | `RbTorchAI.conv2d_symint` |
| `at::conv3d` | `RbTorchAI.conv3d` |
| `at::conv3d_symint` | `RbTorchAI.conv3d_symint` |
| `at::conv_depthwise3d` | `RbTorchAI.conv_depthwise3d` |
| `at::conv_depthwise3d_symint` | `RbTorchAI.conv_depthwise3d_symint` |
| `at::conv_tbc` | `RbTorchAI.conv_tbc` |
| `at::conv_tbc_backward` | `RbTorchAI.conv_tbc_backward` |
| `at::conv_transpose1d` | `RbTorchAI.conv_transpose1d` |
| `at::conv_transpose1d_symint` | `RbTorchAI.conv_transpose1d_symint` |
| `at::conv_transpose2d` | `RbTorchAI.conv_transpose2d` |
| `at::conv_transpose2d_symint` | `RbTorchAI.conv_transpose2d_symint` |
| `at::conv_transpose3d` | `RbTorchAI.conv_transpose3d` |
| `at::conv_transpose3d_symint` | `RbTorchAI.conv_transpose3d_symint` |
| `at::convolution` | `RbTorchAI.convolution` |
| `at::convolution_backward` | `RbTorchAI.convolution_backward` |
| `at::convolution_backward_overrideable` | `RbTorchAI.convolution_backward_overrideable` |
| `at::convolution_backward_overrideable_symint` | `RbTorchAI.convolution_backward_overrideable_symint` |
| `at::convolution_backward_symint` | `RbTorchAI.convolution_backward_symint` |
| `at::convolution_overrideable` | `RbTorchAI.convolution_overrideable` |
| `at::convolution_overrideable_symint` | `RbTorchAI.convolution_overrideable_symint` |
| `at::convolution_symint` | `RbTorchAI.convolution_symint` |
| `at::copy` | `RbTorchAI.copy` |
| `at::copy_sparse_to_sparse` | `RbTorchAI.copy_sparse_to_sparse` |
| `at::copysign` | `RbTorchAI.copysign` |
| `at::corrcoef` | `RbTorchAI.corrcoef` |
| `at::cos` | `RbTorchAI.cos` |
| `at::cosh` | `RbTorchAI.cosh` |
| `at::cosine_embedding_loss` | `RbTorchAI.cosine_embedding_loss` |
| `at::cosine_similarity` | `RbTorchAI.cosine_similarity` |
| `at::count_nonzero` | `RbTorchAI.count_nonzero` |
| `at::cov` | `RbTorchAI.cov` |
| `at::cross` | `RbTorchAI.cross` |
| `at::cross_entropy_loss` | `RbTorchAI.cross_entropy_loss` |
| `at::cross_entropy_loss_symint` | `RbTorchAI.cross_entropy_loss_symint` |
| `at::crow_indices_copy` | `RbTorchAI.crow_indices_copy` |
| `at::ctc_loss` | `RbTorchAI.ctc_loss` |
| `at::cudnn_affine_grid_generator` | `RbTorchAI.cudnn_affine_grid_generator` |
| `at::cudnn_affine_grid_generator_backward` | `RbTorchAI.cudnn_affine_grid_generator_backward` |
| `at::cudnn_batch_norm` | `RbTorchAI.cudnn_batch_norm` |
| `at::cudnn_batch_norm_backward` | `RbTorchAI.cudnn_batch_norm_backward` |
| `at::cudnn_convolution` | `RbTorchAI.cudnn_convolution` |
| `at::cudnn_convolution_add_relu` | `RbTorchAI.cudnn_convolution_add_relu` |
| `at::cudnn_convolution_add_relu_symint` | `RbTorchAI.cudnn_convolution_add_relu_symint` |
| `at::cudnn_convolution_relu` | `RbTorchAI.cudnn_convolution_relu` |
| `at::cudnn_convolution_relu_symint` | `RbTorchAI.cudnn_convolution_relu_symint` |
| `at::cudnn_convolution_symint` | `RbTorchAI.cudnn_convolution_symint` |
| `at::cudnn_convolution_transpose` | `RbTorchAI.cudnn_convolution_transpose` |
| `at::cudnn_convolution_transpose_symint` | `RbTorchAI.cudnn_convolution_transpose_symint` |
| `at::cudnn_grid_sampler` | `RbTorchAI.cudnn_grid_sampler` |
| `at::cudnn_grid_sampler_backward` | `RbTorchAI.cudnn_grid_sampler_backward` |
| `at::cudnn_is_acceptable` | `RbTorchAI.cudnn_is_acceptable` |
| `at::cummax` | `RbTorchAI.cummax` |
| `at::cummaxmin_backward` | `RbTorchAI.cummaxmin_backward` |
| `at::cummin` | `RbTorchAI.cummin` |
| `at::cumprod` | `RbTorchAI.cumprod` |
| `at::cumprod_backward` | `RbTorchAI.cumprod_backward` |
| `at::cumsum` | `RbTorchAI.cumsum` |
| `at::cumulative_trapezoid` | `RbTorchAI.cumulative_trapezoid` |
| `at::deg2rad` | `RbTorchAI.deg2rad` |
| `at::dequantize` | `RbTorchAI.dequantize` |
| `at::det` | `RbTorchAI.det` |
| `at::detach` | `RbTorchAI.detach` |
| `at::detach_copy` | `RbTorchAI.detach_copy` |
| `at::diag` | `RbTorchAI.diag` |
| `at::diag_embed` | `RbTorchAI.diag_embed` |
| `at::diagflat` | `RbTorchAI.diagflat` |
| `at::diagonal` | `RbTorchAI.diagonal` |
| `at::diagonal_backward` | `RbTorchAI.diagonal_backward` |
| `at::diagonal_backward_symint` | `RbTorchAI.diagonal_backward_symint` |
| `at::diagonal_copy` | `RbTorchAI.diagonal_copy` |
| `at::diagonal_scatter` | `RbTorchAI.diagonal_scatter` |
| `at::diff` | `RbTorchAI.diff` |
| `at::digamma` | `RbTorchAI.digamma` |
| `at::dist` | `RbTorchAI.dist` |
| `at::div` | `RbTorchAI.div` |
| `at::divide` | `RbTorchAI.divide` |
| `at::dot` | `RbTorchAI.dot` |
| `at::dropout` | `RbTorchAI.dropout` |
| `at::dsplit` | `RbTorchAI.dsplit` |
| `at::dstack` | `RbTorchAI.dstack` |
| `at::einsum` | `RbTorchAI.einsum` |
| `at::elu` | `RbTorchAI.elu` |
| `at::elu_backward` | `RbTorchAI.elu_backward` |
| `at::embedding` | `RbTorchAI.embedding` |
| `at::embedding_backward` | `RbTorchAI.embedding_backward` |
| `at::embedding_backward_symint` | `RbTorchAI.embedding_backward_symint` |
| `at::embedding_bag` | `RbTorchAI.embedding_bag` |
| `at::embedding_dense_backward` | `RbTorchAI.embedding_dense_backward` |
| `at::embedding_dense_backward_symint` | `RbTorchAI.embedding_dense_backward_symint` |
| `at::embedding_renorm` | `RbTorchAI.embedding_renorm` |
| `at::embedding_sparse_backward` | `RbTorchAI.embedding_sparse_backward` |
| `at::embedding_symint` | `RbTorchAI.embedding_symint` |
| `at::empty` | `RbTorchAI.empty` |
| `at::empty_like` | `RbTorchAI.empty_like` |
| `at::empty_permuted` | `RbTorchAI.empty_permuted` |
| `at::empty_permuted_symint` | `RbTorchAI.empty_permuted_symint` |
| `at::empty_quantized` | `RbTorchAI.empty_quantized` |
| `at::empty_strided` | `RbTorchAI.empty_strided` |
| `at::empty_strided_symint` | `RbTorchAI.empty_strided_symint` |
| `at::empty_symint` | `RbTorchAI.empty_symint` |
| `at::eq` | `RbTorchAI.eq` |
| `at::equal` | `RbTorchAI.equal` |
| `at::erf` | `RbTorchAI.erf` |
| `at::erfc` | `RbTorchAI.erfc` |
| `at::erfinv` | `RbTorchAI.erfinv` |
| `at::exp` | `RbTorchAI.exp` |
| `at::exp2` | `RbTorchAI.exp2` |
| `at::expand_copy` | `RbTorchAI.expand_copy` |
| `at::expand_copy_symint` | `RbTorchAI.expand_copy_symint` |
| `at::expm1` | `RbTorchAI.expm1` |
| `at::exponential` | `RbTorchAI.exponential` |
| `at::eye` | `RbTorchAI.eye` |
| `at::eye_symint` | `RbTorchAI.eye_symint` |
| `at::fake_quantize_per_channel_affine` | `RbTorchAI.fake_quantize_per_channel_affine` |
| `at::fake_quantize_per_channel_affine_cachemask` | `RbTorchAI.fake_quantize_per_channel_affine_cachemask` |
| `at::fake_quantize_per_channel_affine_cachemask_backward` | `RbTorchAI.fake_quantize_per_channel_affine_cachemask_backward` |
| `at::fake_quantize_per_tensor_affine` | `RbTorchAI.fake_quantize_per_tensor_affine` |
| `at::fake_quantize_per_tensor_affine_cachemask` | `RbTorchAI.fake_quantize_per_tensor_affine_cachemask` |
| `at::fake_quantize_per_tensor_affine_cachemask_backward` | `RbTorchAI.fake_quantize_per_tensor_affine_cachemask_backward` |
| `at::fbgemm_linear_fp16_weight` | `RbTorchAI.fbgemm_linear_fp16_weight` |
| `at::fbgemm_linear_fp16_weight_fp32_activation` | `RbTorchAI.fbgemm_linear_fp16_weight_fp32_activation` |
| `at::fbgemm_linear_int8_weight` | `RbTorchAI.fbgemm_linear_int8_weight` |
| `at::fbgemm_linear_int8_weight_fp32_activation` | `RbTorchAI.fbgemm_linear_int8_weight_fp32_activation` |
| `at::fbgemm_linear_quantize_weight` | `RbTorchAI.fbgemm_linear_quantize_weight` |
| `at::fbgemm_pack_gemm_matrix_fp16` | `RbTorchAI.fbgemm_pack_gemm_matrix_fp16` |
| `at::fbgemm_pack_quantized_matrix` | `RbTorchAI.fbgemm_pack_quantized_matrix` |
| `at::feature_alpha_dropout` | `RbTorchAI.feature_alpha_dropout` |
| `at::feature_dropout` | `RbTorchAI.feature_dropout` |
| `at::fft_fft` | `RbTorchAI.fft_fft` |
| `at::fft_fft2` | `RbTorchAI.fft_fft2` |
| `at::fft_fft2_symint` | `RbTorchAI.fft_fft2_symint` |
| `at::fft_fft_symint` | `RbTorchAI.fft_fft_symint` |
| `at::fft_fftfreq` | `RbTorchAI.fft_fftfreq` |
| `at::fft_fftn` | `RbTorchAI.fft_fftn` |
| `at::fft_fftn_symint` | `RbTorchAI.fft_fftn_symint` |
| `at::fft_fftshift` | `RbTorchAI.fft_fftshift` |
| `at::fft_hfft` | `RbTorchAI.fft_hfft` |
| `at::fft_hfft2` | `RbTorchAI.fft_hfft2` |
| `at::fft_hfft2_symint` | `RbTorchAI.fft_hfft2_symint` |
| `at::fft_hfft_symint` | `RbTorchAI.fft_hfft_symint` |
| `at::fft_hfftn` | `RbTorchAI.fft_hfftn` |
| `at::fft_hfftn_symint` | `RbTorchAI.fft_hfftn_symint` |
| `at::fft_ifft` | `RbTorchAI.fft_ifft` |
| `at::fft_ifft2` | `RbTorchAI.fft_ifft2` |
| `at::fft_ifft2_symint` | `RbTorchAI.fft_ifft2_symint` |
| `at::fft_ifft_symint` | `RbTorchAI.fft_ifft_symint` |
| `at::fft_ifftn` | `RbTorchAI.fft_ifftn` |
| `at::fft_ifftn_symint` | `RbTorchAI.fft_ifftn_symint` |
| `at::fft_ifftshift` | `RbTorchAI.fft_ifftshift` |
| `at::fft_ihfft` | `RbTorchAI.fft_ihfft` |
| `at::fft_ihfft2` | `RbTorchAI.fft_ihfft2` |
| `at::fft_ihfft2_symint` | `RbTorchAI.fft_ihfft2_symint` |
| `at::fft_ihfft_symint` | `RbTorchAI.fft_ihfft_symint` |
| `at::fft_ihfftn` | `RbTorchAI.fft_ihfftn` |
| `at::fft_ihfftn_symint` | `RbTorchAI.fft_ihfftn_symint` |
| `at::fft_irfft` | `RbTorchAI.fft_irfft` |
| `at::fft_irfft2` | `RbTorchAI.fft_irfft2` |
| `at::fft_irfft2_symint` | `RbTorchAI.fft_irfft2_symint` |
| `at::fft_irfft_symint` | `RbTorchAI.fft_irfft_symint` |
| `at::fft_irfftn` | `RbTorchAI.fft_irfftn` |
| `at::fft_irfftn_symint` | `RbTorchAI.fft_irfftn_symint` |
| `at::fft_rfft` | `RbTorchAI.fft_rfft` |
| `at::fft_rfft2` | `RbTorchAI.fft_rfft2` |
| `at::fft_rfft2_symint` | `RbTorchAI.fft_rfft2_symint` |
| `at::fft_rfft_symint` | `RbTorchAI.fft_rfft_symint` |
| `at::fft_rfftfreq` | `RbTorchAI.fft_rfftfreq` |
| `at::fft_rfftn` | `RbTorchAI.fft_rfftn` |
| `at::fft_rfftn_symint` | `RbTorchAI.fft_rfftn_symint` |
| `at::fill` | `RbTorchAI.fill` |
| `at::fix` | `RbTorchAI.fix` |
| `at::flatten` | `RbTorchAI.flatten` |
| `at::flatten_dense_tensors` | `RbTorchAI.flatten_dense_tensors` |
| `at::flip` | `RbTorchAI.flip` |
| `at::fliplr` | `RbTorchAI.fliplr` |
| `at::flipud` | `RbTorchAI.flipud` |
| `at::float_power` | `RbTorchAI.float_power` |
| `at::floor` | `RbTorchAI.floor` |
| `at::floor_divide` | `RbTorchAI.floor_divide` |
| `at::fmax` | `RbTorchAI.fmax` |
| `at::fmin` | `RbTorchAI.fmin` |
| `at::fmod` | `RbTorchAI.fmod` |
| `at::for_blob` | `RbTorchAI.for_blob` |
| `at::frac` | `RbTorchAI.frac` |
| `at::fractional_max_pool2d` | `RbTorchAI.fractional_max_pool2d` |
| `at::fractional_max_pool2d_backward` | `RbTorchAI.fractional_max_pool2d_backward` |
| `at::fractional_max_pool3d` | `RbTorchAI.fractional_max_pool3d` |
| `at::fractional_max_pool3d_backward` | `RbTorchAI.fractional_max_pool3d_backward` |
| `at::frexp` | `RbTorchAI.frexp` |
| `at::frobenius_norm` | `RbTorchAI.frobenius_norm` |
| `at::from_blob` | `RbTorchAI.from_blob` |
| `at::from_file` | `RbTorchAI.from_file` |
| `at::full` | `RbTorchAI.full` |
| `at::full_like` | `RbTorchAI.full_like` |
| `at::full_symint` | `RbTorchAI.full_symint` |
| `at::fused_moving_avg_obs_fake_quant` | `RbTorchAI.fused_moving_avg_obs_fake_quant` |
| `at::gather` | `RbTorchAI.gather` |
| `at::gather_backward` | `RbTorchAI.gather_backward` |
| `at::gcd` | `RbTorchAI.gcd` |
| `at::ge` | `RbTorchAI.ge` |
| `at::gelu` | `RbTorchAI.gelu` |
| `at::gelu_backward` | `RbTorchAI.gelu_backward` |
| `at::geometric` | `RbTorchAI.geometric` |
| `at::geqrf` | `RbTorchAI.geqrf` |
| `at::ger` | `RbTorchAI.ger` |
| `at::glu` | `RbTorchAI.glu` |
| `at::glu_backward` | `RbTorchAI.glu_backward` |
| `at::glu_backward_jvp` | `RbTorchAI.glu_backward_jvp` |
| `at::glu_jvp` | `RbTorchAI.glu_jvp` |
| `at::gradient` | `RbTorchAI.gradient` |
| `at::greater` | `RbTorchAI.greater` |
| `at::greater_equal` | `RbTorchAI.greater_equal` |
| `at::grid_sampler` | `RbTorchAI.grid_sampler` |
| `at::grid_sampler_2d` | `RbTorchAI.grid_sampler_2d` |
| `at::grid_sampler_2d_backward` | `RbTorchAI.grid_sampler_2d_backward` |
| `at::grid_sampler_3d` | `RbTorchAI.grid_sampler_3d` |
| `at::grid_sampler_3d_backward` | `RbTorchAI.grid_sampler_3d_backward` |
| `at::group_norm` | `RbTorchAI.group_norm` |
| `at::gru` | `RbTorchAI.gru` |
| `at::gru_cell` | `RbTorchAI.gru_cell` |
| `at::gt` | `RbTorchAI.gt` |
| `at::hamming_window` | `RbTorchAI.hamming_window` |
| `at::hann_window` | `RbTorchAI.hann_window` |
| `at::hardshrink` | `RbTorchAI.hardshrink` |
| `at::hardshrink_backward` | `RbTorchAI.hardshrink_backward` |
| `at::hardsigmoid` | `RbTorchAI.hardsigmoid` |
| `at::hardsigmoid_backward` | `RbTorchAI.hardsigmoid_backward` |
| `at::hardswish` | `RbTorchAI.hardswish` |
| `at::hardswish_backward` | `RbTorchAI.hardswish_backward` |
| `at::hardtanh` | `RbTorchAI.hardtanh` |
| `at::hardtanh_backward` | `RbTorchAI.hardtanh_backward` |
| `at::heaviside` | `RbTorchAI.heaviside` |
| `at::hinge_embedding_loss` | `RbTorchAI.hinge_embedding_loss` |
| `at::histc` | `RbTorchAI.histc` |
| `at::histogram` | `RbTorchAI.histogram` |
| `at::histogramdd` | `RbTorchAI.histogramdd` |
| `at::hsplit` | `RbTorchAI.hsplit` |
| `at::hspmm` | `RbTorchAI.hspmm` |
| `at::hstack` | `RbTorchAI.hstack` |
| `at::huber_loss` | `RbTorchAI.huber_loss` |
| `at::huber_loss_backward` | `RbTorchAI.huber_loss_backward` |
| `at::hypot` | `RbTorchAI.hypot` |
| `at::i0` | `RbTorchAI.i0` |
| `at::igamma` | `RbTorchAI.igamma` |
| `at::igammac` | `RbTorchAI.igammac` |
| `at::im2col` | `RbTorchAI.im2col` |
| `at::imag` | `RbTorchAI.imag` |
| `at::index` | `RbTorchAI.index` |
| `at::index_add` | `RbTorchAI.index_add` |
| `at::index_copy` | `RbTorchAI.index_copy` |
| `at::index_fill` | `RbTorchAI.index_fill` |
| `at::index_put` | `RbTorchAI.index_put` |
| `at::index_reduce` | `RbTorchAI.index_reduce` |
| `at::index_select` | `RbTorchAI.index_select` |
| `at::index_select_backward` | `RbTorchAI.index_select_backward` |
| `at::index_select_backward_symint` | `RbTorchAI.index_select_backward_symint` |
| `at::indices_copy` | `RbTorchAI.indices_copy` |
| `at::infinitely_differentiable_gelu_backward` | `RbTorchAI.infinitely_differentiable_gelu_backward` |
| `at::inner` | `RbTorchAI.inner` |
| `at::instance_norm` | `RbTorchAI.instance_norm` |
| `at::int_repr` | `RbTorchAI.int_repr` |
| `at::inverse` | `RbTorchAI.inverse` |
| `at::is_distributed` | `RbTorchAI.is_distributed` |
| `at::is_nonzero` | `RbTorchAI.is_nonzero` |
| `at::is_same_size` | `RbTorchAI.is_same_size` |
| `at::is_vulkan_available` | `RbTorchAI.is_vulkan_available` |
| `at::isclose` | `RbTorchAI.isclose` |
| `at::isfinite` | `RbTorchAI.isfinite` |
| `at::isin` | `RbTorchAI.isin` |
| `at::isinf` | `RbTorchAI.isinf` |
| `at::isnan` | `RbTorchAI.isnan` |
| `at::isneginf` | `RbTorchAI.isneginf` |
| `at::isposinf` | `RbTorchAI.isposinf` |
| `at::isreal` | `RbTorchAI.isreal` |
| `at::istft` | `RbTorchAI.istft` |
| `at::kaiser_window` | `RbTorchAI.kaiser_window` |
| `at::kl_div` | `RbTorchAI.kl_div` |
| `at::kron` | `RbTorchAI.kron` |
| `at::kthvalue` | `RbTorchAI.kthvalue` |
| `at::kthvalue_symint` | `RbTorchAI.kthvalue_symint` |
| `at::l1_loss` | `RbTorchAI.l1_loss` |
| `at::layer_norm` | `RbTorchAI.layer_norm` |
| `at::layer_norm_symint` | `RbTorchAI.layer_norm_symint` |
| `at::lcm` | `RbTorchAI.lcm` |
| `at::ldexp` | `RbTorchAI.ldexp` |
| `at::le` | `RbTorchAI.le` |
| `at::leaky_relu` | `RbTorchAI.leaky_relu` |
| `at::leaky_relu_backward` | `RbTorchAI.leaky_relu_backward` |
| `at::lerp` | `RbTorchAI.lerp` |
| `at::less` | `RbTorchAI.less` |
| `at::less_equal` | `RbTorchAI.less_equal` |
| `at::lgamma` | `RbTorchAI.lgamma` |
| `at::lift` | `RbTorchAI.lift` |
| `at::lift_fresh` | `RbTorchAI.lift_fresh` |
| `at::lift_fresh_copy` | `RbTorchAI.lift_fresh_copy` |
| `at::linalg_cholesky` | `RbTorchAI.linalg_cholesky` |
| `at::linalg_cholesky_ex` | `RbTorchAI.linalg_cholesky_ex` |
| `at::linalg_cond` | `RbTorchAI.linalg_cond` |
| `at::linalg_cross` | `RbTorchAI.linalg_cross` |
| `at::linalg_det` | `RbTorchAI.linalg_det` |
| `at::linalg_diagonal` | `RbTorchAI.linalg_diagonal` |
| `at::linalg_eig` | `RbTorchAI.linalg_eig` |
| `at::linalg_eigh` | `RbTorchAI.linalg_eigh` |
| `at::linalg_eigvals` | `RbTorchAI.linalg_eigvals` |
| `at::linalg_eigvalsh` | `RbTorchAI.linalg_eigvalsh` |
| `at::linalg_householder_product` | `RbTorchAI.linalg_householder_product` |
| `at::linalg_inv` | `RbTorchAI.linalg_inv` |
| `at::linalg_inv_ex` | `RbTorchAI.linalg_inv_ex` |
| `at::linalg_ldl_factor` | `RbTorchAI.linalg_ldl_factor` |
| `at::linalg_ldl_factor_ex` | `RbTorchAI.linalg_ldl_factor_ex` |
| `at::linalg_ldl_solve` | `RbTorchAI.linalg_ldl_solve` |
| `at::linalg_lstsq` | `RbTorchAI.linalg_lstsq` |
| `at::linalg_lu` | `RbTorchAI.linalg_lu` |
| `at::linalg_lu_factor` | `RbTorchAI.linalg_lu_factor` |
| `at::linalg_lu_factor_ex` | `RbTorchAI.linalg_lu_factor_ex` |
| `at::linalg_lu_solve` | `RbTorchAI.linalg_lu_solve` |
| `at::linalg_matmul` | `RbTorchAI.linalg_matmul` |
| `at::linalg_matrix_exp` | `RbTorchAI.linalg_matrix_exp` |
| `at::linalg_matrix_norm` | `RbTorchAI.linalg_matrix_norm` |
| `at::linalg_matrix_power` | `RbTorchAI.linalg_matrix_power` |
| `at::linalg_matrix_rank` | `RbTorchAI.linalg_matrix_rank` |
| `at::linalg_multi_dot` | `RbTorchAI.linalg_multi_dot` |
| `at::linalg_norm` | `RbTorchAI.linalg_norm` |
| `at::linalg_pinv` | `RbTorchAI.linalg_pinv` |
| `at::linalg_qr` | `RbTorchAI.linalg_qr` |
| `at::linalg_slogdet` | `RbTorchAI.linalg_slogdet` |
| `at::linalg_solve` | `RbTorchAI.linalg_solve` |
| `at::linalg_solve_ex` | `RbTorchAI.linalg_solve_ex` |
| `at::linalg_solve_triangular` | `RbTorchAI.linalg_solve_triangular` |
| `at::linalg_svd` | `RbTorchAI.linalg_svd` |
| `at::linalg_svdvals` | `RbTorchAI.linalg_svdvals` |
| `at::linalg_tensorinv` | `RbTorchAI.linalg_tensorinv` |
| `at::linalg_tensorsolve` | `RbTorchAI.linalg_tensorsolve` |
| `at::linalg_vander` | `RbTorchAI.linalg_vander` |
| `at::linalg_vander_symint` | `RbTorchAI.linalg_vander_symint` |
| `at::linalg_vecdot` | `RbTorchAI.linalg_vecdot` |
| `at::linalg_vector_norm` | `RbTorchAI.linalg_vector_norm` |
| `at::linear` | `RbTorchAI.linear` |
| `at::linear_backward` | `RbTorchAI.linear_backward` |
| `at::linspace` | `RbTorchAI.linspace` |
| `at::log` | `RbTorchAI.log` |
| `at::log10` | `RbTorchAI.log10` |
| `at::log1p` | `RbTorchAI.log1p` |
| `at::log2` | `RbTorchAI.log2` |
| `at::log_normal` | `RbTorchAI.log_normal` |
| `at::log_sigmoid` | `RbTorchAI.log_sigmoid` |
| `at::log_sigmoid_backward` | `RbTorchAI.log_sigmoid_backward` |
| `at::log_sigmoid_forward` | `RbTorchAI.log_sigmoid_forward` |
| `at::log_softmax` | `RbTorchAI.log_softmax` |
| `at::logaddexp` | `RbTorchAI.logaddexp` |
| `at::logaddexp2` | `RbTorchAI.logaddexp2` |
| `at::logcumsumexp` | `RbTorchAI.logcumsumexp` |
| `at::logdet` | `RbTorchAI.logdet` |
| `at::logical_and` | `RbTorchAI.logical_and` |
| `at::logical_not` | `RbTorchAI.logical_not` |
| `at::logical_or` | `RbTorchAI.logical_or` |
| `at::logical_xor` | `RbTorchAI.logical_xor` |
| `at::logit` | `RbTorchAI.logit` |
| `at::logit_backward` | `RbTorchAI.logit_backward` |
| `at::logspace` | `RbTorchAI.logspace` |
| `at::logsumexp` | `RbTorchAI.logsumexp` |
| `at::lstm` | `RbTorchAI.lstm` |
| `at::lstm_cell` | `RbTorchAI.lstm_cell` |
| `at::lstm_mps_backward` | `RbTorchAI.lstm_mps_backward` |
| `at::lt` | `RbTorchAI.lt` |
| `at::lu_solve` | `RbTorchAI.lu_solve` |
| `at::lu_unpack` | `RbTorchAI.lu_unpack` |
| `at::margin_ranking_loss` | `RbTorchAI.margin_ranking_loss` |
| `at::masked_fill` | `RbTorchAI.masked_fill` |
| `at::masked_scatter` | `RbTorchAI.masked_scatter` |
| `at::masked_scatter_backward` | `RbTorchAI.masked_scatter_backward` |
| `at::masked_scatter_backward_symint` | `RbTorchAI.masked_scatter_backward_symint` |
| `at::masked_select` | `RbTorchAI.masked_select` |
| `at::masked_select_backward` | `RbTorchAI.masked_select_backward` |
| `at::matmul` | `RbTorchAI.matmul` |
| `at::matmul_backward` | `RbTorchAI.matmul_backward` |
| `at::matrix_exp` | `RbTorchAI.matrix_exp` |
| `at::matrix_exp_backward` | `RbTorchAI.matrix_exp_backward` |
| `at::matrix_power` | `RbTorchAI.matrix_power` |
| `at::max` | `RbTorchAI.max` |
| `at::max_pool1d` | `RbTorchAI.max_pool1d` |
| `at::max_pool1d_with_indices` | `RbTorchAI.max_pool1d_with_indices` |
| `at::max_pool2d` | `RbTorchAI.max_pool2d` |
| `at::max_pool2d_backward` | `RbTorchAI.max_pool2d_backward` |
| `at::max_pool2d_with_indices` | `RbTorchAI.max_pool2d_with_indices` |
| `at::max_pool2d_with_indices_backward` | `RbTorchAI.max_pool2d_with_indices_backward` |
| `at::max_pool3d` | `RbTorchAI.max_pool3d` |
| `at::max_pool3d_with_indices` | `RbTorchAI.max_pool3d_with_indices` |
| `at::max_pool3d_with_indices_backward` | `RbTorchAI.max_pool3d_with_indices_backward` |
| `at::max_unpool2d` | `RbTorchAI.max_unpool2d` |
| `at::max_unpool2d_symint` | `RbTorchAI.max_unpool2d_symint` |
| `at::max_unpool3d` | `RbTorchAI.max_unpool3d` |
| `at::max_unpool3d_symint` | `RbTorchAI.max_unpool3d_symint` |
| `at::maximum` | `RbTorchAI.maximum` |
| `at::mean` | `RbTorchAI.mean` |
| `at::median` | `RbTorchAI.median` |
| `at::meshgrid` | `RbTorchAI.meshgrid` |
| `at::min` | `RbTorchAI.min` |
| `at::minimum` | `RbTorchAI.minimum` |
| `at::miopen_batch_norm` | `RbTorchAI.miopen_batch_norm` |
| `at::miopen_batch_norm_backward` | `RbTorchAI.miopen_batch_norm_backward` |
| `at::miopen_convolution` | `RbTorchAI.miopen_convolution` |
| `at::miopen_convolution_add_relu` | `RbTorchAI.miopen_convolution_add_relu` |
| `at::miopen_convolution_add_relu_symint` | `RbTorchAI.miopen_convolution_add_relu_symint` |
| `at::miopen_convolution_relu` | `RbTorchAI.miopen_convolution_relu` |
| `at::miopen_convolution_relu_symint` | `RbTorchAI.miopen_convolution_relu_symint` |
| `at::miopen_convolution_symint` | `RbTorchAI.miopen_convolution_symint` |
| `at::miopen_convolution_transpose` | `RbTorchAI.miopen_convolution_transpose` |
| `at::miopen_convolution_transpose_symint` | `RbTorchAI.miopen_convolution_transpose_symint` |
| `at::miopen_depthwise_convolution` | `RbTorchAI.miopen_depthwise_convolution` |
| `at::miopen_depthwise_convolution_symint` | `RbTorchAI.miopen_depthwise_convolution_symint` |
| `at::miopen_rnn` | `RbTorchAI.miopen_rnn` |
| `at::miopen_rnn_backward` | `RbTorchAI.miopen_rnn_backward` |
| `at::mish` | `RbTorchAI.mish` |
| `at::mish_backward` | `RbTorchAI.mish_backward` |
| `at::mkldnn_adaptive_avg_pool2d` | `RbTorchAI.mkldnn_adaptive_avg_pool2d` |
| `at::mkldnn_adaptive_avg_pool2d_backward` | `RbTorchAI.mkldnn_adaptive_avg_pool2d_backward` |
| `at::mkldnn_convolution` | `RbTorchAI.mkldnn_convolution` |
| `at::mkldnn_convolution_symint` | `RbTorchAI.mkldnn_convolution_symint` |
| `at::mkldnn_linear` | `RbTorchAI.mkldnn_linear` |
| `at::mkldnn_linear_backward` | `RbTorchAI.mkldnn_linear_backward` |
| `at::mkldnn_linear_backward_input` | `RbTorchAI.mkldnn_linear_backward_input` |
| `at::mkldnn_linear_backward_weights` | `RbTorchAI.mkldnn_linear_backward_weights` |
| `at::mkldnn_max_pool2d` | `RbTorchAI.mkldnn_max_pool2d` |
| `at::mkldnn_max_pool2d_backward` | `RbTorchAI.mkldnn_max_pool2d_backward` |
| `at::mkldnn_max_pool3d` | `RbTorchAI.mkldnn_max_pool3d` |
| `at::mkldnn_max_pool3d_backward` | `RbTorchAI.mkldnn_max_pool3d_backward` |
| `at::mkldnn_reorder_conv2d_weight` | `RbTorchAI.mkldnn_reorder_conv2d_weight` |
| `at::mkldnn_reorder_conv2d_weight_symint` | `RbTorchAI.mkldnn_reorder_conv2d_weight_symint` |
| `at::mkldnn_reorder_conv3d_weight` | `RbTorchAI.mkldnn_reorder_conv3d_weight` |
| `at::mkldnn_reorder_conv3d_weight_symint` | `RbTorchAI.mkldnn_reorder_conv3d_weight_symint` |
| `at::mkldnn_rnn_layer` | `RbTorchAI.mkldnn_rnn_layer` |
| `at::mkldnn_rnn_layer_backward` | `RbTorchAI.mkldnn_rnn_layer_backward` |
| `at::mm` | `RbTorchAI.mm` |
| `at::mode` | `RbTorchAI.mode` |
| `at::moveaxis` | `RbTorchAI.moveaxis` |
| `at::movedim` | `RbTorchAI.movedim` |
| `at::mps_convolution_backward` | `RbTorchAI.mps_convolution_backward` |
| `at::mps_convolution_backward_symint` | `RbTorchAI.mps_convolution_backward_symint` |
| `at::mps_convolution_transpose_backward` | `RbTorchAI.mps_convolution_transpose_backward` |
| `at::mps_convolution_transpose_backward_symint` | `RbTorchAI.mps_convolution_transpose_backward_symint` |
| `at::mse_loss` | `RbTorchAI.mse_loss` |
| `at::mse_loss_backward` | `RbTorchAI.mse_loss_backward` |
| `at::msort` | `RbTorchAI.msort` |
| `at::mul` | `RbTorchAI.mul` |
| `at::multi_margin_loss` | `RbTorchAI.multi_margin_loss` |
| `at::multi_margin_loss_backward` | `RbTorchAI.multi_margin_loss_backward` |
| `at::multilabel_margin_loss` | `RbTorchAI.multilabel_margin_loss` |
| `at::multilabel_margin_loss_backward` | `RbTorchAI.multilabel_margin_loss_backward` |
| `at::multilabel_margin_loss_forward` | `RbTorchAI.multilabel_margin_loss_forward` |
| `at::multinomial` | `RbTorchAI.multinomial` |
| `at::multinomial_symint` | `RbTorchAI.multinomial_symint` |
| `at::multiply` | `RbTorchAI.multiply` |
| `at::mv` | `RbTorchAI.mv` |
| `at::mvlgamma` | `RbTorchAI.mvlgamma` |
| `at::nan_to_num` | `RbTorchAI.nan_to_num` |
| `at::nanmean` | `RbTorchAI.nanmean` |
| `at::nanmedian` | `RbTorchAI.nanmedian` |
| `at::nanquantile` | `RbTorchAI.nanquantile` |
| `at::nansum` | `RbTorchAI.nansum` |
| `at::narrow` | `RbTorchAI.narrow` |
| `at::narrow_copy` | `RbTorchAI.narrow_copy` |
| `at::narrow_copy_symint` | `RbTorchAI.narrow_copy_symint` |
| `at::narrow_symint` | `RbTorchAI.narrow_symint` |
| `at::native_batch_norm` | `RbTorchAI.native_batch_norm` |
| `at::native_batch_norm_backward` | `RbTorchAI.native_batch_norm_backward` |
| `at::native_channel_shuffle` | `RbTorchAI.native_channel_shuffle` |
| `at::native_channel_shuffle_symint` | `RbTorchAI.native_channel_shuffle_symint` |
| `at::native_dropout` | `RbTorchAI.native_dropout` |
| `at::native_dropout_backward` | `RbTorchAI.native_dropout_backward` |
| `at::native_group_norm` | `RbTorchAI.native_group_norm` |
| `at::native_group_norm_backward` | `RbTorchAI.native_group_norm_backward` |
| `at::native_group_norm_backward_symint` | `RbTorchAI.native_group_norm_backward_symint` |
| `at::native_group_norm_symint` | `RbTorchAI.native_group_norm_symint` |
| `at::native_layer_norm` | `RbTorchAI.native_layer_norm` |
| `at::native_layer_norm_backward` | `RbTorchAI.native_layer_norm_backward` |
| `at::native_layer_norm_backward_symint` | `RbTorchAI.native_layer_norm_backward_symint` |
| `at::native_layer_norm_symint` | `RbTorchAI.native_layer_norm_symint` |
| `at::native_norm` | `RbTorchAI.native_norm` |
| `at::ne` | `RbTorchAI.ne` |
| `at::neg` | `RbTorchAI.neg` |
| `at::negative` | `RbTorchAI.negative` |
| `at::nested_to_padded_tensor` | `RbTorchAI.nested_to_padded_tensor` |
| `at::nextafter` | `RbTorchAI.nextafter` |
| `at::nll_loss` | `RbTorchAI.nll_loss` |
| `at::nll_loss2d` | `RbTorchAI.nll_loss2d` |
| `at::nll_loss2d_backward` | `RbTorchAI.nll_loss2d_backward` |
| `at::nll_loss2d_backward_symint` | `RbTorchAI.nll_loss2d_backward_symint` |
| `at::nll_loss2d_forward` | `RbTorchAI.nll_loss2d_forward` |
| `at::nll_loss2d_forward_symint` | `RbTorchAI.nll_loss2d_forward_symint` |
| `at::nll_loss2d_symint` | `RbTorchAI.nll_loss2d_symint` |
| `at::nll_loss_backward` | `RbTorchAI.nll_loss_backward` |
| `at::nll_loss_backward_symint` | `RbTorchAI.nll_loss_backward_symint` |
| `at::nll_loss_forward` | `RbTorchAI.nll_loss_forward` |
| `at::nll_loss_forward_symint` | `RbTorchAI.nll_loss_forward_symint` |
| `at::nll_loss_nd` | `RbTorchAI.nll_loss_nd` |
| `at::nll_loss_nd_symint` | `RbTorchAI.nll_loss_nd_symint` |
| `at::nll_loss_symint` | `RbTorchAI.nll_loss_symint` |
| `at::nonzero` | `RbTorchAI.nonzero` |
| `at::nonzero_numpy` | `RbTorchAI.nonzero_numpy` |
| `at::nonzero_static` | `RbTorchAI.nonzero_static` |
| `at::nonzero_static_symint` | `RbTorchAI.nonzero_static_symint` |
| `at::norm` | `RbTorchAI.norm` |
| `at::norm_except_dim` | `RbTorchAI.norm_except_dim` |
| `at::normal` | `RbTorchAI.normal` |
| `at::normal_functional` | `RbTorchAI.normal_functional` |
| `at::normal_symint` | `RbTorchAI.normal_symint` |
| `at::not_equal` | `RbTorchAI.not_equal` |
| `at::nuclear_norm` | `RbTorchAI.nuclear_norm` |
| `at::one_hot` | `RbTorchAI.one_hot` |
| `at::ones` | `RbTorchAI.ones` |
| `at::ones_like` | `RbTorchAI.ones_like` |
| `at::ones_symint` | `RbTorchAI.ones_symint` |
| `at::orgqr` | `RbTorchAI.orgqr` |
| `at::ormqr` | `RbTorchAI.ormqr` |
| `at::outer` | `RbTorchAI.outer` |
| `at::pad` | `RbTorchAI.pad` |
| `at::pad_sequence` | `RbTorchAI.pad_sequence` |
| `at::pad_symint` | `RbTorchAI.pad_symint` |
| `at::pairwise_distance` | `RbTorchAI.pairwise_distance` |
| `at::pdist` | `RbTorchAI.pdist` |
| `at::permute` | `RbTorchAI.permute` |
| `at::permute_copy` | `RbTorchAI.permute_copy` |
| `at::pinverse` | `RbTorchAI.pinverse` |
| `at::pixel_shuffle` | `RbTorchAI.pixel_shuffle` |
| `at::pixel_unshuffle` | `RbTorchAI.pixel_unshuffle` |
| `at::poisson` | `RbTorchAI.poisson` |
| `at::poisson_nll_loss` | `RbTorchAI.poisson_nll_loss` |
| `at::polar` | `RbTorchAI.polar` |
| `at::polygamma` | `RbTorchAI.polygamma` |
| `at::positive` | `RbTorchAI.positive` |
| `at::pow` | `RbTorchAI.pow` |
| `at::prelu` | `RbTorchAI.prelu` |
| `at::prod` | `RbTorchAI.prod` |
| `at::promote_types` | `RbTorchAI.promote_types` |
| `at::put` | `RbTorchAI.put` |
| `at::q_per_channel_axis` | `RbTorchAI.q_per_channel_axis` |
| `at::q_per_channel_scales` | `RbTorchAI.q_per_channel_scales` |
| `at::q_per_channel_zero_points` | `RbTorchAI.q_per_channel_zero_points` |
| `at::q_scale` | `RbTorchAI.q_scale` |
| `at::q_zero_point` | `RbTorchAI.q_zero_point` |
| `at::qr` | `RbTorchAI.qr` |
| `at::quantile` | `RbTorchAI.quantile` |
| `at::quantize_per_channel` | `RbTorchAI.quantize_per_channel` |
| `at::quantize_per_tensor` | `RbTorchAI.quantize_per_tensor` |
| `at::quantize_per_tensor_dynamic` | `RbTorchAI.quantize_per_tensor_dynamic` |
| `at::quantized_batch_norm` | `RbTorchAI.quantized_batch_norm` |
| `at::quantized_gru_cell` | `RbTorchAI.quantized_gru_cell` |
| `at::quantized_lstm_cell` | `RbTorchAI.quantized_lstm_cell` |
| `at::quantized_max_pool1d` | `RbTorchAI.quantized_max_pool1d` |
| `at::quantized_max_pool2d` | `RbTorchAI.quantized_max_pool2d` |
| `at::quantized_max_pool3d` | `RbTorchAI.quantized_max_pool3d` |
| `at::quantized_rnn_relu_cell` | `RbTorchAI.quantized_rnn_relu_cell` |
| `at::quantized_rnn_tanh_cell` | `RbTorchAI.quantized_rnn_tanh_cell` |
| `at::rad2deg` | `RbTorchAI.rad2deg` |
| `at::rand` | `RbTorchAI.rand` |
| `at::rand_like` | `RbTorchAI.rand_like` |
| `at::rand_symint` | `RbTorchAI.rand_symint` |
| `at::randint` | `RbTorchAI.randint` |
| `at::randint_like` | `RbTorchAI.randint_like` |
| `at::randint_like_symint` | `RbTorchAI.randint_like_symint` |
| `at::randint_symint` | `RbTorchAI.randint_symint` |
| `at::randn` | `RbTorchAI.randn` |
| `at::randn_like` | `RbTorchAI.randn_like` |
| `at::randn_symint` | `RbTorchAI.randn_symint` |
| `at::random` | `RbTorchAI.random` |
| `at::randperm` | `RbTorchAI.randperm` |
| `at::randperm_symint` | `RbTorchAI.randperm_symint` |
| `at::range` | `RbTorchAI.range` |
| `at::ravel` | `RbTorchAI.ravel` |
| `at::real` | `RbTorchAI.real` |
| `at::reciprocal` | `RbTorchAI.reciprocal` |
| `at::reflection_pad1d` | `RbTorchAI.reflection_pad1d` |
| `at::reflection_pad1d_backward` | `RbTorchAI.reflection_pad1d_backward` |
| `at::reflection_pad1d_backward_symint` | `RbTorchAI.reflection_pad1d_backward_symint` |
| `at::reflection_pad1d_symint` | `RbTorchAI.reflection_pad1d_symint` |
| `at::reflection_pad2d` | `RbTorchAI.reflection_pad2d` |
| `at::reflection_pad2d_backward` | `RbTorchAI.reflection_pad2d_backward` |
| `at::reflection_pad2d_backward_symint` | `RbTorchAI.reflection_pad2d_backward_symint` |
| `at::reflection_pad2d_symint` | `RbTorchAI.reflection_pad2d_symint` |
| `at::reflection_pad3d` | `RbTorchAI.reflection_pad3d` |
| `at::reflection_pad3d_backward` | `RbTorchAI.reflection_pad3d_backward` |
| `at::reflection_pad3d_backward_symint` | `RbTorchAI.reflection_pad3d_backward_symint` |
| `at::reflection_pad3d_symint` | `RbTorchAI.reflection_pad3d_symint` |
| `at::relu` | `RbTorchAI.relu` |
| `at::relu6` | `RbTorchAI.relu6` |
| `at::remainder` | `RbTorchAI.remainder` |
| `at::renorm` | `RbTorchAI.renorm` |
| `at::repeat_interleave` | `RbTorchAI.repeat_interleave` |
| `at::repeat_interleave_symint` | `RbTorchAI.repeat_interleave_symint` |
| `at::replication_pad1d` | `RbTorchAI.replication_pad1d` |
| `at::replication_pad1d_backward` | `RbTorchAI.replication_pad1d_backward` |
| `at::replication_pad1d_backward_symint` | `RbTorchAI.replication_pad1d_backward_symint` |
| `at::replication_pad1d_symint` | `RbTorchAI.replication_pad1d_symint` |
| `at::replication_pad2d` | `RbTorchAI.replication_pad2d` |
| `at::replication_pad2d_backward` | `RbTorchAI.replication_pad2d_backward` |
| `at::replication_pad2d_backward_symint` | `RbTorchAI.replication_pad2d_backward_symint` |
| `at::replication_pad2d_symint` | `RbTorchAI.replication_pad2d_symint` |
| `at::replication_pad3d` | `RbTorchAI.replication_pad3d` |
| `at::replication_pad3d_backward` | `RbTorchAI.replication_pad3d_backward` |
| `at::replication_pad3d_backward_symint` | `RbTorchAI.replication_pad3d_backward_symint` |
| `at::replication_pad3d_symint` | `RbTorchAI.replication_pad3d_symint` |
| `at::reshape` | `RbTorchAI.reshape` |
| `at::reshape_symint` | `RbTorchAI.reshape_symint` |
| `at::resize` | `RbTorchAI.resize` |
| `at::resize_as` | `RbTorchAI.resize_as` |
| `at::resize_as_sparse` | `RbTorchAI.resize_as_sparse` |
| `at::resize_symint` | `RbTorchAI.resize_symint` |
| `at::resolve_conj` | `RbTorchAI.resolve_conj` |
| `at::resolve_neg` | `RbTorchAI.resolve_neg` |
| `at::result_type` | `RbTorchAI.result_type` |
| `at::rms_norm` | `RbTorchAI.rms_norm` |
| `at::rms_norm_symint` | `RbTorchAI.rms_norm_symint` |
| `at::rnn_relu` | `RbTorchAI.rnn_relu` |
| `at::rnn_relu_cell` | `RbTorchAI.rnn_relu_cell` |
| `at::rnn_tanh` | `RbTorchAI.rnn_tanh` |
| `at::rnn_tanh_cell` | `RbTorchAI.rnn_tanh_cell` |
| `at::roll` | `RbTorchAI.roll` |
| `at::roll_symint` | `RbTorchAI.roll_symint` |
| `at::rot90` | `RbTorchAI.rot90` |
| `at::round` | `RbTorchAI.round` |
| `at::row_indices_copy` | `RbTorchAI.row_indices_copy` |
| `at::row_stack` | `RbTorchAI.row_stack` |
| `at::rrelu` | `RbTorchAI.rrelu` |
| `at::rrelu_with_noise` | `RbTorchAI.rrelu_with_noise` |
| `at::rrelu_with_noise_backward` | `RbTorchAI.rrelu_with_noise_backward` |
| `at::rrelu_with_noise_functional` | `RbTorchAI.rrelu_with_noise_functional` |
| `at::rsqrt` | `RbTorchAI.rsqrt` |
| `at::rsub` | `RbTorchAI.rsub` |
| `at::scalar_tensor` | `RbTorchAI.scalar_tensor` |
| `at::scaled_dot_product_attention` | `RbTorchAI.scaled_dot_product_attention` |
| `at::scatter` | `RbTorchAI.scatter` |
| `at::scatter_add` | `RbTorchAI.scatter_add` |
| `at::scatter_reduce` | `RbTorchAI.scatter_reduce` |
| `at::searchsorted` | `RbTorchAI.searchsorted` |
| `at::segment_reduce` | `RbTorchAI.segment_reduce` |
| `at::select` | `RbTorchAI.select` |
| `at::select_backward` | `RbTorchAI.select_backward` |
| `at::select_backward_symint` | `RbTorchAI.select_backward_symint` |
| `at::select_copy` | `RbTorchAI.select_copy` |
| `at::select_copy_symint` | `RbTorchAI.select_copy_symint` |
| `at::select_scatter` | `RbTorchAI.select_scatter` |
| `at::select_scatter_symint` | `RbTorchAI.select_scatter_symint` |
| `at::select_symint` | `RbTorchAI.select_symint` |
| `at::selu` | `RbTorchAI.selu` |
| `at::set` | `RbTorchAI.set` |
| `at::set_symint` | `RbTorchAI.set_symint` |
| `at::sgn` | `RbTorchAI.sgn` |
| `at::sigmoid` | `RbTorchAI.sigmoid` |
| `at::sigmoid_backward` | `RbTorchAI.sigmoid_backward` |
| `at::sign` | `RbTorchAI.sign` |
| `at::signbit` | `RbTorchAI.signbit` |
| `at::silu` | `RbTorchAI.silu` |
| `at::silu_backward` | `RbTorchAI.silu_backward` |
| `at::sin` | `RbTorchAI.sin` |
| `at::sinc` | `RbTorchAI.sinc` |
| `at::sinh` | `RbTorchAI.sinh` |
| `at::size` | `RbTorchAI.size` |
| `at::slice` | `RbTorchAI.slice` |
| `at::slice_backward` | `RbTorchAI.slice_backward` |
| `at::slice_backward_symint` | `RbTorchAI.slice_backward_symint` |
| `at::slice_copy` | `RbTorchAI.slice_copy` |
| `at::slice_copy_symint` | `RbTorchAI.slice_copy_symint` |
| `at::slice_inverse` | `RbTorchAI.slice_inverse` |
| `at::slice_inverse_symint` | `RbTorchAI.slice_inverse_symint` |
| `at::slice_scatter` | `RbTorchAI.slice_scatter` |
| `at::slice_scatter_symint` | `RbTorchAI.slice_scatter_symint` |
| `at::slice_symint` | `RbTorchAI.slice_symint` |
| `at::slogdet` | `RbTorchAI.slogdet` |
| `at::slow_conv3d` | `RbTorchAI.slow_conv3d` |
| `at::slow_conv3d_forward` | `RbTorchAI.slow_conv3d_forward` |
| `at::slow_conv3d_forward_symint` | `RbTorchAI.slow_conv3d_forward_symint` |
| `at::slow_conv3d_symint` | `RbTorchAI.slow_conv3d_symint` |
| `at::slow_conv_dilated2d` | `RbTorchAI.slow_conv_dilated2d` |
| `at::slow_conv_dilated2d_symint` | `RbTorchAI.slow_conv_dilated2d_symint` |
| `at::slow_conv_dilated3d` | `RbTorchAI.slow_conv_dilated3d` |
| `at::slow_conv_dilated3d_symint` | `RbTorchAI.slow_conv_dilated3d_symint` |
| `at::slow_conv_transpose2d` | `RbTorchAI.slow_conv_transpose2d` |
| `at::slow_conv_transpose2d_symint` | `RbTorchAI.slow_conv_transpose2d_symint` |
| `at::slow_conv_transpose3d` | `RbTorchAI.slow_conv_transpose3d` |
| `at::slow_conv_transpose3d_symint` | `RbTorchAI.slow_conv_transpose3d_symint` |
| `at::smm` | `RbTorchAI.smm` |
| `at::smooth_l1_loss` | `RbTorchAI.smooth_l1_loss` |
| `at::smooth_l1_loss_backward` | `RbTorchAI.smooth_l1_loss_backward` |
| `at::soft_margin_loss` | `RbTorchAI.soft_margin_loss` |
| `at::soft_margin_loss_backward` | `RbTorchAI.soft_margin_loss_backward` |
| `at::softmax` | `RbTorchAI.softmax` |
| `at::softplus` | `RbTorchAI.softplus` |
| `at::softplus_backward` | `RbTorchAI.softplus_backward` |
| `at::softshrink` | `RbTorchAI.softshrink` |
| `at::softshrink_backward` | `RbTorchAI.softshrink_backward` |
| `at::sort` | `RbTorchAI.sort` |
| `at::sparse_bsc_tensor` | `RbTorchAI.sparse_bsc_tensor` |
| `at::sparse_bsr_tensor` | `RbTorchAI.sparse_bsr_tensor` |
| `at::sparse_compressed_tensor` | `RbTorchAI.sparse_compressed_tensor` |
| `at::sparse_compressed_tensor_symint` | `RbTorchAI.sparse_compressed_tensor_symint` |
| `at::sparse_coo_tensor` | `RbTorchAI.sparse_coo_tensor` |
| `at::sparse_csc_tensor` | `RbTorchAI.sparse_csc_tensor` |
| `at::sparse_csr_tensor` | `RbTorchAI.sparse_csr_tensor` |
| `at::sparse_resize` | `RbTorchAI.sparse_resize` |
| `at::sparse_resize_and_clear` | `RbTorchAI.sparse_resize_and_clear` |
| `at::sparse_sampled_addmm` | `RbTorchAI.sparse_sampled_addmm` |
| `at::special_airy_ai` | `RbTorchAI.special_airy_ai` |
| `at::special_bessel_j0` | `RbTorchAI.special_bessel_j0` |
| `at::special_bessel_j1` | `RbTorchAI.special_bessel_j1` |
| `at::special_bessel_y0` | `RbTorchAI.special_bessel_y0` |
| `at::special_bessel_y1` | `RbTorchAI.special_bessel_y1` |
| `at::special_chebyshev_polynomial_t` | `RbTorchAI.special_chebyshev_polynomial_t` |
| `at::special_chebyshev_polynomial_u` | `RbTorchAI.special_chebyshev_polynomial_u` |
| `at::special_chebyshev_polynomial_v` | `RbTorchAI.special_chebyshev_polynomial_v` |
| `at::special_chebyshev_polynomial_w` | `RbTorchAI.special_chebyshev_polynomial_w` |
| `at::special_digamma` | `RbTorchAI.special_digamma` |
| `at::special_entr` | `RbTorchAI.special_entr` |
| `at::special_erf` | `RbTorchAI.special_erf` |
| `at::special_erfc` | `RbTorchAI.special_erfc` |
| `at::special_erfcx` | `RbTorchAI.special_erfcx` |
| `at::special_erfinv` | `RbTorchAI.special_erfinv` |
| `at::special_exp2` | `RbTorchAI.special_exp2` |
| `at::special_expit` | `RbTorchAI.special_expit` |
| `at::special_expm1` | `RbTorchAI.special_expm1` |
| `at::special_gammainc` | `RbTorchAI.special_gammainc` |
| `at::special_gammaincc` | `RbTorchAI.special_gammaincc` |
| `at::special_gammaln` | `RbTorchAI.special_gammaln` |
| `at::special_hermite_polynomial_h` | `RbTorchAI.special_hermite_polynomial_h` |
| `at::special_hermite_polynomial_he` | `RbTorchAI.special_hermite_polynomial_he` |
| `at::special_i0` | `RbTorchAI.special_i0` |
| `at::special_i0e` | `RbTorchAI.special_i0e` |
| `at::special_i1` | `RbTorchAI.special_i1` |
| `at::special_i1e` | `RbTorchAI.special_i1e` |
| `at::special_laguerre_polynomial_l` | `RbTorchAI.special_laguerre_polynomial_l` |
| `at::special_legendre_polynomial_p` | `RbTorchAI.special_legendre_polynomial_p` |
| `at::special_log1p` | `RbTorchAI.special_log1p` |
| `at::special_log_ndtr` | `RbTorchAI.special_log_ndtr` |
| `at::special_log_softmax` | `RbTorchAI.special_log_softmax` |
| `at::special_logit` | `RbTorchAI.special_logit` |
| `at::special_logsumexp` | `RbTorchAI.special_logsumexp` |
| `at::special_modified_bessel_i0` | `RbTorchAI.special_modified_bessel_i0` |
| `at::special_modified_bessel_i1` | `RbTorchAI.special_modified_bessel_i1` |
| `at::special_modified_bessel_k0` | `RbTorchAI.special_modified_bessel_k0` |
| `at::special_modified_bessel_k1` | `RbTorchAI.special_modified_bessel_k1` |
| `at::special_multigammaln` | `RbTorchAI.special_multigammaln` |
| `at::special_ndtr` | `RbTorchAI.special_ndtr` |
| `at::special_ndtri` | `RbTorchAI.special_ndtri` |
| `at::special_polygamma` | `RbTorchAI.special_polygamma` |
| `at::special_psi` | `RbTorchAI.special_psi` |
| `at::special_round` | `RbTorchAI.special_round` |
| `at::special_scaled_modified_bessel_k0` | `RbTorchAI.special_scaled_modified_bessel_k0` |
| `at::special_scaled_modified_bessel_k1` | `RbTorchAI.special_scaled_modified_bessel_k1` |
| `at::special_shifted_chebyshev_polynomial_t` | `RbTorchAI.special_shifted_chebyshev_polynomial_t` |
| `at::special_shifted_chebyshev_polynomial_u` | `RbTorchAI.special_shifted_chebyshev_polynomial_u` |
| `at::special_shifted_chebyshev_polynomial_v` | `RbTorchAI.special_shifted_chebyshev_polynomial_v` |
| `at::special_shifted_chebyshev_polynomial_w` | `RbTorchAI.special_shifted_chebyshev_polynomial_w` |
| `at::special_sinc` | `RbTorchAI.special_sinc` |
| `at::special_softmax` | `RbTorchAI.special_softmax` |
| `at::special_spherical_bessel_j0` | `RbTorchAI.special_spherical_bessel_j0` |
| `at::special_xlog1py` | `RbTorchAI.special_xlog1py` |
| `at::special_xlogy` | `RbTorchAI.special_xlogy` |
| `at::special_zeta` | `RbTorchAI.special_zeta` |
| `at::split` | `RbTorchAI.split` |
| `at::split_copy` | `RbTorchAI.split_copy` |
| `at::split_copy_symint` | `RbTorchAI.split_copy_symint` |
| `at::split_symint` | `RbTorchAI.split_symint` |
| `at::split_with_sizes` | `RbTorchAI.split_with_sizes` |
| `at::split_with_sizes_copy` | `RbTorchAI.split_with_sizes_copy` |
| `at::split_with_sizes_copy_symint` | `RbTorchAI.split_with_sizes_copy_symint` |
| `at::split_with_sizes_symint` | `RbTorchAI.split_with_sizes_symint` |
| `at::sqrt` | `RbTorchAI.sqrt` |
| `at::square` | `RbTorchAI.square` |
| `at::squeeze` | `RbTorchAI.squeeze` |
| `at::squeeze_copy` | `RbTorchAI.squeeze_copy` |
| `at::sspaddmm` | `RbTorchAI.sspaddmm` |
| `at::stack` | `RbTorchAI.stack` |
| `at::std` | `RbTorchAI.std` |
| `at::std_mean` | `RbTorchAI.std_mean` |
| `at::stft` | `RbTorchAI.stft` |
| `at::stride` | `RbTorchAI.stride` |
| `at::sub` | `RbTorchAI.sub` |
| `at::subtract` | `RbTorchAI.subtract` |
| `at::sum` | `RbTorchAI.sum` |
| `at::svd` | `RbTorchAI.svd` |
| `at::swapaxes` | `RbTorchAI.swapaxes` |
| `at::swapdims` | `RbTorchAI.swapdims` |
| `at::sym_constrain_range` | `RbTorchAI.sym_constrain_range` |
| `at::sym_constrain_range_for_size` | `RbTorchAI.sym_constrain_range_for_size` |
| `at::t` | `RbTorchAI.t` |
| `at::t_copy` | `RbTorchAI.t_copy` |
| `at::take` | `RbTorchAI.take` |
| `at::take_along_dim` | `RbTorchAI.take_along_dim` |
| `at::tan` | `RbTorchAI.tan` |
| `at::tanh` | `RbTorchAI.tanh` |
| `at::tanh_backward` | `RbTorchAI.tanh_backward` |
| `at::tensor_split` | `RbTorchAI.tensor_split` |
| `at::tensor_split_symint` | `RbTorchAI.tensor_split_symint` |
| `at::tensordot` | `RbTorchAI.tensordot` |
| `at::thnn_conv2d` | `RbTorchAI.thnn_conv2d` |
| `at::thnn_conv2d_symint` | `RbTorchAI.thnn_conv2d_symint` |
| `at::threshold` | `RbTorchAI.threshold` |
| `at::threshold_backward` | `RbTorchAI.threshold_backward` |
| `at::tile` | `RbTorchAI.tile` |
| `at::tile_symint` | `RbTorchAI.tile_symint` |
| `at::to_dense_backward` | `RbTorchAI.to_dense_backward` |
| `at::to_mkldnn_backward` | `RbTorchAI.to_mkldnn_backward` |
| `at::topk` | `RbTorchAI.topk` |
| `at::topk_symint` | `RbTorchAI.topk_symint` |
| `at::trace` | `RbTorchAI.trace` |
| `at::trace_backward` | `RbTorchAI.trace_backward` |
| `at::trace_backward_symint` | `RbTorchAI.trace_backward_symint` |
| `at::transpose` | `RbTorchAI.transpose` |
| `at::transpose_copy` | `RbTorchAI.transpose_copy` |
| `at::trapezoid` | `RbTorchAI.trapezoid` |
| `at::trapz` | `RbTorchAI.trapz` |
| `at::triangular_solve` | `RbTorchAI.triangular_solve` |
| `at::tril` | `RbTorchAI.tril` |
| `at::tril_indices` | `RbTorchAI.tril_indices` |
| `at::triplet_margin_loss` | `RbTorchAI.triplet_margin_loss` |
| `at::triu` | `RbTorchAI.triu` |
| `at::triu_indices` | `RbTorchAI.triu_indices` |
| `at::true_divide` | `RbTorchAI.true_divide` |
| `at::trunc` | `RbTorchAI.trunc` |
| `at::unbind` | `RbTorchAI.unbind` |
| `at::unbind_copy` | `RbTorchAI.unbind_copy` |
| `at::unflatten` | `RbTorchAI.unflatten` |
| `at::unflatten_dense_tensors` | `RbTorchAI.unflatten_dense_tensors` |
| `at::unflatten_symint` | `RbTorchAI.unflatten_symint` |
| `at::unfold_backward` | `RbTorchAI.unfold_backward` |
| `at::unfold_backward_symint` | `RbTorchAI.unfold_backward_symint` |
| `at::unfold_copy` | `RbTorchAI.unfold_copy` |
| `at::uniform` | `RbTorchAI.uniform` |
| `at::unique_consecutive` | `RbTorchAI.unique_consecutive` |
| `at::unique_dim` | `RbTorchAI.unique_dim` |
| `at::unique_dim_consecutive` | `RbTorchAI.unique_dim_consecutive` |
| `at::unsafe_chunk` | `RbTorchAI.unsafe_chunk` |
| `at::unsafe_split` | `RbTorchAI.unsafe_split` |
| `at::unsafe_split_symint` | `RbTorchAI.unsafe_split_symint` |
| `at::unsafe_split_with_sizes` | `RbTorchAI.unsafe_split_with_sizes` |
| `at::unsafe_split_with_sizes_symint` | `RbTorchAI.unsafe_split_with_sizes_symint` |
| `at::unsqueeze` | `RbTorchAI.unsqueeze` |
| `at::unsqueeze_copy` | `RbTorchAI.unsqueeze_copy` |
| `at::upsample_bicubic2d` | `RbTorchAI.upsample_bicubic2d` |
| `at::upsample_bicubic2d_backward` | `RbTorchAI.upsample_bicubic2d_backward` |
| `at::upsample_bicubic2d_backward_symint` | `RbTorchAI.upsample_bicubic2d_backward_symint` |
| `at::upsample_bicubic2d_symint` | `RbTorchAI.upsample_bicubic2d_symint` |
| `at::upsample_bilinear2d` | `RbTorchAI.upsample_bilinear2d` |
| `at::upsample_bilinear2d_backward` | `RbTorchAI.upsample_bilinear2d_backward` |
| `at::upsample_bilinear2d_backward_symint` | `RbTorchAI.upsample_bilinear2d_backward_symint` |
| `at::upsample_bilinear2d_symint` | `RbTorchAI.upsample_bilinear2d_symint` |
| `at::upsample_linear1d` | `RbTorchAI.upsample_linear1d` |
| `at::upsample_linear1d_backward` | `RbTorchAI.upsample_linear1d_backward` |
| `at::upsample_linear1d_backward_symint` | `RbTorchAI.upsample_linear1d_backward_symint` |
| `at::upsample_linear1d_symint` | `RbTorchAI.upsample_linear1d_symint` |
| `at::upsample_nearest1d` | `RbTorchAI.upsample_nearest1d` |
| `at::upsample_nearest1d_backward` | `RbTorchAI.upsample_nearest1d_backward` |
| `at::upsample_nearest1d_backward_symint` | `RbTorchAI.upsample_nearest1d_backward_symint` |
| `at::upsample_nearest1d_symint` | `RbTorchAI.upsample_nearest1d_symint` |
| `at::upsample_nearest2d` | `RbTorchAI.upsample_nearest2d` |
| `at::upsample_nearest2d_backward` | `RbTorchAI.upsample_nearest2d_backward` |
| `at::upsample_nearest2d_backward_symint` | `RbTorchAI.upsample_nearest2d_backward_symint` |
| `at::upsample_nearest2d_symint` | `RbTorchAI.upsample_nearest2d_symint` |
| `at::upsample_nearest3d` | `RbTorchAI.upsample_nearest3d` |
| `at::upsample_nearest3d_backward` | `RbTorchAI.upsample_nearest3d_backward` |
| `at::upsample_nearest3d_backward_symint` | `RbTorchAI.upsample_nearest3d_backward_symint` |
| `at::upsample_nearest3d_symint` | `RbTorchAI.upsample_nearest3d_symint` |
| `at::upsample_trilinear3d` | `RbTorchAI.upsample_trilinear3d` |
| `at::upsample_trilinear3d_backward` | `RbTorchAI.upsample_trilinear3d_backward` |
| `at::upsample_trilinear3d_backward_symint` | `RbTorchAI.upsample_trilinear3d_backward_symint` |
| `at::upsample_trilinear3d_symint` | `RbTorchAI.upsample_trilinear3d_symint` |
| `at::value_selecting_reduction_backward` | `RbTorchAI.value_selecting_reduction_backward` |
| `at::value_selecting_reduction_backward_symint` | `RbTorchAI.value_selecting_reduction_backward_symint` |
| `at::values_copy` | `RbTorchAI.values_copy` |
| `at::vander` | `RbTorchAI.vander` |
| `at::var` | `RbTorchAI.var` |
| `at::var_mean` | `RbTorchAI.var_mean` |
| `at::vdot` | `RbTorchAI.vdot` |
| `at::view_as_complex` | `RbTorchAI.view_as_complex` |
| `at::view_as_complex_copy` | `RbTorchAI.view_as_complex_copy` |
| `at::view_as_real` | `RbTorchAI.view_as_real` |
| `at::view_as_real_copy` | `RbTorchAI.view_as_real_copy` |
| `at::view_copy` | `RbTorchAI.view_copy` |
| `at::view_copy_symint` | `RbTorchAI.view_copy_symint` |
| `at::vsplit` | `RbTorchAI.vsplit` |
| `at::vstack` | `RbTorchAI.vstack` |
| `at::where` | `RbTorchAI.where` |
| `at::xlogy` | `RbTorchAI.xlogy` |
| `at::zero` | `RbTorchAI.zero` |
| `at::zeros` | `RbTorchAI.zeros` |
| `at::zeros_like` | `RbTorchAI.zeros_like` |
| `at::zeros_symint` | `RbTorchAI.zeros_symint` |

## 0.3 — Metody Tensor, mutacje i warianty out (0.3.0)

Zakres obejmuje 1693 funkcje modułu, 561 metod instancji i konstruktor Tensor.
Część metod pochodzi z 0.1 i otrzymała obsługę kolejnych przeciążeń.
Testy sprawdzają dostępność nazw i zachowanie wybranych operacji CPU, w tym
współdzielenie pamięci, kolejność buforów i tożsamość obiektów Ruby.
Ograniczenia typów i obsługi gradientów opisano w [README](README.md).

| PyTorch C++ | Ruby |
|---|---|
| `at::Tensor::Tensor` | `RbTorchAI::Tensor.new` |
| `at::Tensor::abs` | `RbTorchAI::Tensor#abs` |
| `at::Tensor::abs_` | `RbTorchAI::Tensor#abs_` |
| `at::Tensor::absolute` | `RbTorchAI::Tensor#absolute` |
| `at::Tensor::absolute_` | `RbTorchAI::Tensor#absolute_` |
| `at::Tensor::acos` | `RbTorchAI::Tensor#acos` |
| `at::Tensor::acos_` | `RbTorchAI::Tensor#acos_` |
| `at::Tensor::acosh` | `RbTorchAI::Tensor#acosh` |
| `at::Tensor::acosh_` | `RbTorchAI::Tensor#acosh_` |
| `at::Tensor::add` | `RbTorchAI::Tensor#add` |
| `at::Tensor::add_` | `RbTorchAI::Tensor#add_` |
| `at::Tensor::addbmm` | `RbTorchAI::Tensor#addbmm` |
| `at::Tensor::addbmm_` | `RbTorchAI::Tensor#addbmm_` |
| `at::Tensor::addcdiv` | `RbTorchAI::Tensor#addcdiv` |
| `at::Tensor::addcdiv_` | `RbTorchAI::Tensor#addcdiv_` |
| `at::Tensor::addcmul` | `RbTorchAI::Tensor#addcmul` |
| `at::Tensor::addcmul_` | `RbTorchAI::Tensor#addcmul_` |
| `at::Tensor::addmm` | `RbTorchAI::Tensor#addmm` |
| `at::Tensor::addmm_` | `RbTorchAI::Tensor#addmm_` |
| `at::Tensor::addmv` | `RbTorchAI::Tensor#addmv` |
| `at::Tensor::addmv_` | `RbTorchAI::Tensor#addmv_` |
| `at::Tensor::addr` | `RbTorchAI::Tensor#addr` |
| `at::Tensor::addr_` | `RbTorchAI::Tensor#addr_` |
| `at::Tensor::adjoint` | `RbTorchAI::Tensor#adjoint` |
| `at::Tensor::alias` | `RbTorchAI::Tensor#alias` |
| `at::Tensor::align_as` | `RbTorchAI::Tensor#align_as` |
| `at::Tensor::align_to` | `RbTorchAI::Tensor#align_to` |
| `at::Tensor::all` | `RbTorchAI::Tensor#all` |
| `at::Tensor::allclose` | `RbTorchAI::Tensor#allclose` |
| `at::Tensor::amax` | `RbTorchAI::Tensor#amax` |
| `at::Tensor::amin` | `RbTorchAI::Tensor#amin` |
| `at::Tensor::aminmax` | `RbTorchAI::Tensor#aminmax` |
| `at::Tensor::angle` | `RbTorchAI::Tensor#angle` |
| `at::Tensor::any` | `RbTorchAI::Tensor#any` |
| `at::Tensor::arccos` | `RbTorchAI::Tensor#arccos` |
| `at::Tensor::arccos_` | `RbTorchAI::Tensor#arccos_` |
| `at::Tensor::arccosh` | `RbTorchAI::Tensor#arccosh` |
| `at::Tensor::arccosh_` | `RbTorchAI::Tensor#arccosh_` |
| `at::Tensor::arcsin` | `RbTorchAI::Tensor#arcsin` |
| `at::Tensor::arcsin_` | `RbTorchAI::Tensor#arcsin_` |
| `at::Tensor::arcsinh` | `RbTorchAI::Tensor#arcsinh` |
| `at::Tensor::arcsinh_` | `RbTorchAI::Tensor#arcsinh_` |
| `at::Tensor::arctan` | `RbTorchAI::Tensor#arctan` |
| `at::Tensor::arctan2` | `RbTorchAI::Tensor#arctan2` |
| `at::Tensor::arctan2_` | `RbTorchAI::Tensor#arctan2_` |
| `at::Tensor::arctan_` | `RbTorchAI::Tensor#arctan_` |
| `at::Tensor::arctanh` | `RbTorchAI::Tensor#arctanh` |
| `at::Tensor::arctanh_` | `RbTorchAI::Tensor#arctanh_` |
| `at::Tensor::argmax` | `RbTorchAI::Tensor#argmax` |
| `at::Tensor::argmin` | `RbTorchAI::Tensor#argmin` |
| `at::Tensor::argsort` | `RbTorchAI::Tensor#argsort` |
| `at::Tensor::argwhere` | `RbTorchAI::Tensor#argwhere` |
| `at::Tensor::as_strided` | `RbTorchAI::Tensor#as_strided` |
| `at::Tensor::as_strided_` | `RbTorchAI::Tensor#as_strided_` |
| `at::Tensor::as_strided__symint` | `RbTorchAI::Tensor#as_strided__symint` |
| `at::Tensor::as_strided_scatter` | `RbTorchAI::Tensor#as_strided_scatter` |
| `at::Tensor::as_strided_scatter_symint` | `RbTorchAI::Tensor#as_strided_scatter_symint` |
| `at::Tensor::as_strided_symint` | `RbTorchAI::Tensor#as_strided_symint` |
| `at::Tensor::asin` | `RbTorchAI::Tensor#asin` |
| `at::Tensor::asin_` | `RbTorchAI::Tensor#asin_` |
| `at::Tensor::asinh` | `RbTorchAI::Tensor#asinh` |
| `at::Tensor::asinh_` | `RbTorchAI::Tensor#asinh_` |
| `at::Tensor::atan` | `RbTorchAI::Tensor#atan` |
| `at::Tensor::atan2` | `RbTorchAI::Tensor#atan2` |
| `at::Tensor::atan2_` | `RbTorchAI::Tensor#atan2_` |
| `at::Tensor::atan_` | `RbTorchAI::Tensor#atan_` |
| `at::Tensor::atanh` | `RbTorchAI::Tensor#atanh` |
| `at::Tensor::atanh_` | `RbTorchAI::Tensor#atanh_` |
| `at::Tensor::baddbmm` | `RbTorchAI::Tensor#baddbmm` |
| `at::Tensor::baddbmm_` | `RbTorchAI::Tensor#baddbmm_` |
| `at::Tensor::bernoulli` | `RbTorchAI::Tensor#bernoulli` |
| `at::Tensor::bernoulli_` | `RbTorchAI::Tensor#bernoulli_` |
| `at::Tensor::bincount` | `RbTorchAI::Tensor#bincount` |
| `at::Tensor::bincount_symint` | `RbTorchAI::Tensor#bincount_symint` |
| `at::Tensor::bitwise_and` | `RbTorchAI::Tensor#bitwise_and` |
| `at::Tensor::bitwise_and_` | `RbTorchAI::Tensor#bitwise_and_` |
| `at::Tensor::bitwise_left_shift` | `RbTorchAI::Tensor#bitwise_left_shift` |
| `at::Tensor::bitwise_left_shift_` | `RbTorchAI::Tensor#bitwise_left_shift_` |
| `at::Tensor::bitwise_not` | `RbTorchAI::Tensor#bitwise_not` |
| `at::Tensor::bitwise_not_` | `RbTorchAI::Tensor#bitwise_not_` |
| `at::Tensor::bitwise_or` | `RbTorchAI::Tensor#bitwise_or` |
| `at::Tensor::bitwise_or_` | `RbTorchAI::Tensor#bitwise_or_` |
| `at::Tensor::bitwise_right_shift` | `RbTorchAI::Tensor#bitwise_right_shift` |
| `at::Tensor::bitwise_right_shift_` | `RbTorchAI::Tensor#bitwise_right_shift_` |
| `at::Tensor::bitwise_xor` | `RbTorchAI::Tensor#bitwise_xor` |
| `at::Tensor::bitwise_xor_` | `RbTorchAI::Tensor#bitwise_xor_` |
| `at::Tensor::bmm` | `RbTorchAI::Tensor#bmm` |
| `at::Tensor::broadcast_to` | `RbTorchAI::Tensor#broadcast_to` |
| `at::Tensor::broadcast_to_symint` | `RbTorchAI::Tensor#broadcast_to_symint` |
| `at::Tensor::cauchy_` | `RbTorchAI::Tensor#cauchy_` |
| `at::Tensor::ccol_indices` | `RbTorchAI::Tensor#ccol_indices` |
| `at::Tensor::ceil` | `RbTorchAI::Tensor#ceil` |
| `at::Tensor::ceil_` | `RbTorchAI::Tensor#ceil_` |
| `at::Tensor::chalf` | `RbTorchAI::Tensor#chalf` |
| `at::Tensor::cholesky` | `RbTorchAI::Tensor#cholesky` |
| `at::Tensor::cholesky_inverse` | `RbTorchAI::Tensor#cholesky_inverse` |
| `at::Tensor::cholesky_solve` | `RbTorchAI::Tensor#cholesky_solve` |
| `at::Tensor::chunk` | `RbTorchAI::Tensor#chunk` |
| `at::Tensor::clamp` | `RbTorchAI::Tensor#clamp` |
| `at::Tensor::clamp_` | `RbTorchAI::Tensor#clamp_` |
| `at::Tensor::clamp_max` | `RbTorchAI::Tensor#clamp_max` |
| `at::Tensor::clamp_max_` | `RbTorchAI::Tensor#clamp_max_` |
| `at::Tensor::clamp_min` | `RbTorchAI::Tensor#clamp_min` |
| `at::Tensor::clamp_min_` | `RbTorchAI::Tensor#clamp_min_` |
| `at::Tensor::clip` | `RbTorchAI::Tensor#clip` |
| `at::Tensor::clip_` | `RbTorchAI::Tensor#clip_` |
| `at::Tensor::clone` | `RbTorchAI::Tensor#clone` |
| `at::Tensor::coalesce` | `RbTorchAI::Tensor#coalesce` |
| `at::Tensor::col_indices` | `RbTorchAI::Tensor#col_indices` |
| `at::Tensor::conj_physical` | `RbTorchAI::Tensor#conj_physical` |
| `at::Tensor::conj_physical_` | `RbTorchAI::Tensor#conj_physical_` |
| `at::Tensor::contiguous` | `RbTorchAI::Tensor#contiguous` |
| `at::Tensor::copy_` | `RbTorchAI::Tensor#copy_` |
| `at::Tensor::copysign` | `RbTorchAI::Tensor#copysign` |
| `at::Tensor::copysign_` | `RbTorchAI::Tensor#copysign_` |
| `at::Tensor::corrcoef` | `RbTorchAI::Tensor#corrcoef` |
| `at::Tensor::cos` | `RbTorchAI::Tensor#cos` |
| `at::Tensor::cos_` | `RbTorchAI::Tensor#cos_` |
| `at::Tensor::cosh` | `RbTorchAI::Tensor#cosh` |
| `at::Tensor::cosh_` | `RbTorchAI::Tensor#cosh_` |
| `at::Tensor::count_nonzero` | `RbTorchAI::Tensor#count_nonzero` |
| `at::Tensor::cov` | `RbTorchAI::Tensor#cov` |
| `at::Tensor::cross` | `RbTorchAI::Tensor#cross` |
| `at::Tensor::crow_indices` | `RbTorchAI::Tensor#crow_indices` |
| `at::Tensor::cummax` | `RbTorchAI::Tensor#cummax` |
| `at::Tensor::cummin` | `RbTorchAI::Tensor#cummin` |
| `at::Tensor::cumprod` | `RbTorchAI::Tensor#cumprod` |
| `at::Tensor::cumprod_` | `RbTorchAI::Tensor#cumprod_` |
| `at::Tensor::cumsum` | `RbTorchAI::Tensor#cumsum` |
| `at::Tensor::cumsum_` | `RbTorchAI::Tensor#cumsum_` |
| `at::Tensor::data_ptr` | `RbTorchAI::Tensor#data_ptr` |
| `at::Tensor::deg2rad` | `RbTorchAI::Tensor#deg2rad` |
| `at::Tensor::deg2rad_` | `RbTorchAI::Tensor#deg2rad_` |
| `at::Tensor::dense_dim` | `RbTorchAI::Tensor#dense_dim` |
| `at::Tensor::dequantize` | `RbTorchAI::Tensor#dequantize` |
| `at::Tensor::det` | `RbTorchAI::Tensor#det` |
| `at::Tensor::detach` | `RbTorchAI::Tensor#detach` |
| `at::Tensor::detach_` | `RbTorchAI::Tensor#detach_` |
| `at::Tensor::device` | `RbTorchAI::Tensor#device` |
| `at::Tensor::diag` | `RbTorchAI::Tensor#diag` |
| `at::Tensor::diag_embed` | `RbTorchAI::Tensor#diag_embed` |
| `at::Tensor::diagflat` | `RbTorchAI::Tensor#diagflat` |
| `at::Tensor::diagonal` | `RbTorchAI::Tensor#diagonal` |
| `at::Tensor::diagonal_scatter` | `RbTorchAI::Tensor#diagonal_scatter` |
| `at::Tensor::diff` | `RbTorchAI::Tensor#diff` |
| `at::Tensor::digamma` | `RbTorchAI::Tensor#digamma` |
| `at::Tensor::digamma_` | `RbTorchAI::Tensor#digamma_` |
| `at::Tensor::dim` | `RbTorchAI::Tensor#dim` |
| `at::Tensor::dist` | `RbTorchAI::Tensor#dist` |
| `at::Tensor::div` | `RbTorchAI::Tensor#div` |
| `at::Tensor::div_` | `RbTorchAI::Tensor#div_` |
| `at::Tensor::divide` | `RbTorchAI::Tensor#divide` |
| `at::Tensor::divide_` | `RbTorchAI::Tensor#divide_` |
| `at::Tensor::dot` | `RbTorchAI::Tensor#dot` |
| `at::Tensor::dsplit` | `RbTorchAI::Tensor#dsplit` |
| `at::Tensor::eq` | `RbTorchAI::Tensor#eq` |
| `at::Tensor::eq_` | `RbTorchAI::Tensor#eq_` |
| `at::Tensor::equal` | `RbTorchAI::Tensor#equal` |
| `at::Tensor::erf` | `RbTorchAI::Tensor#erf` |
| `at::Tensor::erf_` | `RbTorchAI::Tensor#erf_` |
| `at::Tensor::erfc` | `RbTorchAI::Tensor#erfc` |
| `at::Tensor::erfc_` | `RbTorchAI::Tensor#erfc_` |
| `at::Tensor::erfinv` | `RbTorchAI::Tensor#erfinv` |
| `at::Tensor::erfinv_` | `RbTorchAI::Tensor#erfinv_` |
| `at::Tensor::exp` | `RbTorchAI::Tensor#exp` |
| `at::Tensor::exp2` | `RbTorchAI::Tensor#exp2` |
| `at::Tensor::exp2_` | `RbTorchAI::Tensor#exp2_` |
| `at::Tensor::exp_` | `RbTorchAI::Tensor#exp_` |
| `at::Tensor::expand` | `RbTorchAI::Tensor#expand` |
| `at::Tensor::expand_as` | `RbTorchAI::Tensor#expand_as` |
| `at::Tensor::expand_symint` | `RbTorchAI::Tensor#expand_symint` |
| `at::Tensor::expm1` | `RbTorchAI::Tensor#expm1` |
| `at::Tensor::expm1_` | `RbTorchAI::Tensor#expm1_` |
| `at::Tensor::exponential_` | `RbTorchAI::Tensor#exponential_` |
| `at::Tensor::fill_` | `RbTorchAI::Tensor#fill_` |
| `at::Tensor::fill_diagonal_` | `RbTorchAI::Tensor#fill_diagonal_` |
| `at::Tensor::fix` | `RbTorchAI::Tensor#fix` |
| `at::Tensor::fix_` | `RbTorchAI::Tensor#fix_` |
| `at::Tensor::flatten` | `RbTorchAI::Tensor#flatten` |
| `at::Tensor::flip` | `RbTorchAI::Tensor#flip` |
| `at::Tensor::fliplr` | `RbTorchAI::Tensor#fliplr` |
| `at::Tensor::flipud` | `RbTorchAI::Tensor#flipud` |
| `at::Tensor::float_power` | `RbTorchAI::Tensor#float_power` |
| `at::Tensor::float_power_` | `RbTorchAI::Tensor#float_power_` |
| `at::Tensor::floor` | `RbTorchAI::Tensor#floor` |
| `at::Tensor::floor_` | `RbTorchAI::Tensor#floor_` |
| `at::Tensor::floor_divide` | `RbTorchAI::Tensor#floor_divide` |
| `at::Tensor::floor_divide_` | `RbTorchAI::Tensor#floor_divide_` |
| `at::Tensor::fmax` | `RbTorchAI::Tensor#fmax` |
| `at::Tensor::fmin` | `RbTorchAI::Tensor#fmin` |
| `at::Tensor::fmod` | `RbTorchAI::Tensor#fmod` |
| `at::Tensor::fmod_` | `RbTorchAI::Tensor#fmod_` |
| `at::Tensor::frac` | `RbTorchAI::Tensor#frac` |
| `at::Tensor::frac_` | `RbTorchAI::Tensor#frac_` |
| `at::Tensor::frexp` | `RbTorchAI::Tensor#frexp` |
| `at::Tensor::gather` | `RbTorchAI::Tensor#gather` |
| `at::Tensor::gcd` | `RbTorchAI::Tensor#gcd` |
| `at::Tensor::gcd_` | `RbTorchAI::Tensor#gcd_` |
| `at::Tensor::ge` | `RbTorchAI::Tensor#ge` |
| `at::Tensor::ge_` | `RbTorchAI::Tensor#ge_` |
| `at::Tensor::geometric_` | `RbTorchAI::Tensor#geometric_` |
| `at::Tensor::geqrf` | `RbTorchAI::Tensor#geqrf` |
| `at::Tensor::ger` | `RbTorchAI::Tensor#ger` |
| `at::Tensor::greater` | `RbTorchAI::Tensor#greater` |
| `at::Tensor::greater_` | `RbTorchAI::Tensor#greater_` |
| `at::Tensor::greater_equal` | `RbTorchAI::Tensor#greater_equal` |
| `at::Tensor::greater_equal_` | `RbTorchAI::Tensor#greater_equal_` |
| `at::Tensor::gt` | `RbTorchAI::Tensor#gt` |
| `at::Tensor::gt_` | `RbTorchAI::Tensor#gt_` |
| `at::Tensor::hardshrink` | `RbTorchAI::Tensor#hardshrink` |
| `at::Tensor::hardshrink_backward` | `RbTorchAI::Tensor#hardshrink_backward` |
| `at::Tensor::heaviside` | `RbTorchAI::Tensor#heaviside` |
| `at::Tensor::heaviside_` | `RbTorchAI::Tensor#heaviside_` |
| `at::Tensor::histc` | `RbTorchAI::Tensor#histc` |
| `at::Tensor::histogram` | `RbTorchAI::Tensor#histogram` |
| `at::Tensor::hsplit` | `RbTorchAI::Tensor#hsplit` |
| `at::Tensor::hypot` | `RbTorchAI::Tensor#hypot` |
| `at::Tensor::hypot_` | `RbTorchAI::Tensor#hypot_` |
| `at::Tensor::i0` | `RbTorchAI::Tensor#i0` |
| `at::Tensor::i0_` | `RbTorchAI::Tensor#i0_` |
| `at::Tensor::igamma` | `RbTorchAI::Tensor#igamma` |
| `at::Tensor::igamma_` | `RbTorchAI::Tensor#igamma_` |
| `at::Tensor::igammac` | `RbTorchAI::Tensor#igammac` |
| `at::Tensor::igammac_` | `RbTorchAI::Tensor#igammac_` |
| `at::Tensor::index` | `RbTorchAI::Tensor#index` |
| `at::Tensor::index_add` | `RbTorchAI::Tensor#index_add` |
| `at::Tensor::index_add_` | `RbTorchAI::Tensor#index_add_` |
| `at::Tensor::index_copy` | `RbTorchAI::Tensor#index_copy` |
| `at::Tensor::index_copy_` | `RbTorchAI::Tensor#index_copy_` |
| `at::Tensor::index_fill` | `RbTorchAI::Tensor#index_fill` |
| `at::Tensor::index_fill_` | `RbTorchAI::Tensor#index_fill_` |
| `at::Tensor::index_put` | `RbTorchAI::Tensor#index_put` |
| `at::Tensor::index_put_` | `RbTorchAI::Tensor#index_put_` |
| `at::Tensor::index_reduce` | `RbTorchAI::Tensor#index_reduce` |
| `at::Tensor::index_reduce_` | `RbTorchAI::Tensor#index_reduce_` |
| `at::Tensor::index_select` | `RbTorchAI::Tensor#index_select` |
| `at::Tensor::indices` | `RbTorchAI::Tensor#indices` |
| `at::Tensor::inner` | `RbTorchAI::Tensor#inner` |
| `at::Tensor::int_repr` | `RbTorchAI::Tensor#int_repr` |
| `at::Tensor::inverse` | `RbTorchAI::Tensor#inverse` |
| `at::Tensor::is_coalesced` | `RbTorchAI::Tensor#is_coalesced` |
| `at::Tensor::is_cpu` | `RbTorchAI::Tensor#is_cpu` |
| `at::Tensor::is_distributed` | `RbTorchAI::Tensor#is_distributed` |
| `at::Tensor::is_nonzero` | `RbTorchAI::Tensor#is_nonzero` |
| `at::Tensor::is_pinned` | `RbTorchAI::Tensor#is_pinned` |
| `at::Tensor::is_same_size` | `RbTorchAI::Tensor#is_same_size` |
| `at::Tensor::is_set_to` | `RbTorchAI::Tensor#is_set_to` |
| `at::Tensor::isclose` | `RbTorchAI::Tensor#isclose` |
| `at::Tensor::isfinite` | `RbTorchAI::Tensor#isfinite` |
| `at::Tensor::isinf` | `RbTorchAI::Tensor#isinf` |
| `at::Tensor::isnan` | `RbTorchAI::Tensor#isnan` |
| `at::Tensor::isneginf` | `RbTorchAI::Tensor#isneginf` |
| `at::Tensor::isposinf` | `RbTorchAI::Tensor#isposinf` |
| `at::Tensor::isreal` | `RbTorchAI::Tensor#isreal` |
| `at::Tensor::istft` | `RbTorchAI::Tensor#istft` |
| `at::Tensor::item` | `RbTorchAI::Tensor#item` |
| `at::Tensor::kron` | `RbTorchAI::Tensor#kron` |
| `at::Tensor::kthvalue` | `RbTorchAI::Tensor#kthvalue` |
| `at::Tensor::kthvalue_symint` | `RbTorchAI::Tensor#kthvalue_symint` |
| `at::Tensor::layout` | `RbTorchAI::Tensor#layout` |
| `at::Tensor::lcm` | `RbTorchAI::Tensor#lcm` |
| `at::Tensor::lcm_` | `RbTorchAI::Tensor#lcm_` |
| `at::Tensor::ldexp` | `RbTorchAI::Tensor#ldexp` |
| `at::Tensor::ldexp_` | `RbTorchAI::Tensor#ldexp_` |
| `at::Tensor::le` | `RbTorchAI::Tensor#le` |
| `at::Tensor::le_` | `RbTorchAI::Tensor#le_` |
| `at::Tensor::lerp` | `RbTorchAI::Tensor#lerp` |
| `at::Tensor::lerp_` | `RbTorchAI::Tensor#lerp_` |
| `at::Tensor::less` | `RbTorchAI::Tensor#less` |
| `at::Tensor::less_` | `RbTorchAI::Tensor#less_` |
| `at::Tensor::less_equal` | `RbTorchAI::Tensor#less_equal` |
| `at::Tensor::less_equal_` | `RbTorchAI::Tensor#less_equal_` |
| `at::Tensor::lgamma` | `RbTorchAI::Tensor#lgamma` |
| `at::Tensor::lgamma_` | `RbTorchAI::Tensor#lgamma_` |
| `at::Tensor::log` | `RbTorchAI::Tensor#log` |
| `at::Tensor::log10` | `RbTorchAI::Tensor#log10` |
| `at::Tensor::log10_` | `RbTorchAI::Tensor#log10_` |
| `at::Tensor::log1p` | `RbTorchAI::Tensor#log1p` |
| `at::Tensor::log1p_` | `RbTorchAI::Tensor#log1p_` |
| `at::Tensor::log2` | `RbTorchAI::Tensor#log2` |
| `at::Tensor::log2_` | `RbTorchAI::Tensor#log2_` |
| `at::Tensor::log_` | `RbTorchAI::Tensor#log_` |
| `at::Tensor::log_normal_` | `RbTorchAI::Tensor#log_normal_` |
| `at::Tensor::log_softmax` | `RbTorchAI::Tensor#log_softmax` |
| `at::Tensor::logaddexp` | `RbTorchAI::Tensor#logaddexp` |
| `at::Tensor::logaddexp2` | `RbTorchAI::Tensor#logaddexp2` |
| `at::Tensor::logcumsumexp` | `RbTorchAI::Tensor#logcumsumexp` |
| `at::Tensor::logdet` | `RbTorchAI::Tensor#logdet` |
| `at::Tensor::logical_and` | `RbTorchAI::Tensor#logical_and` |
| `at::Tensor::logical_and_` | `RbTorchAI::Tensor#logical_and_` |
| `at::Tensor::logical_not` | `RbTorchAI::Tensor#logical_not` |
| `at::Tensor::logical_not_` | `RbTorchAI::Tensor#logical_not_` |
| `at::Tensor::logical_or` | `RbTorchAI::Tensor#logical_or` |
| `at::Tensor::logical_or_` | `RbTorchAI::Tensor#logical_or_` |
| `at::Tensor::logical_xor` | `RbTorchAI::Tensor#logical_xor` |
| `at::Tensor::logical_xor_` | `RbTorchAI::Tensor#logical_xor_` |
| `at::Tensor::logit` | `RbTorchAI::Tensor#logit` |
| `at::Tensor::logit_` | `RbTorchAI::Tensor#logit_` |
| `at::Tensor::logsumexp` | `RbTorchAI::Tensor#logsumexp` |
| `at::Tensor::lt` | `RbTorchAI::Tensor#lt` |
| `at::Tensor::lt_` | `RbTorchAI::Tensor#lt_` |
| `at::Tensor::lu_solve` | `RbTorchAI::Tensor#lu_solve` |
| `at::Tensor::mH` | `RbTorchAI::Tensor#mH` |
| `at::Tensor::mT` | `RbTorchAI::Tensor#mT` |
| `at::Tensor::masked_fill` | `RbTorchAI::Tensor#masked_fill` |
| `at::Tensor::masked_fill_` | `RbTorchAI::Tensor#masked_fill_` |
| `at::Tensor::masked_scatter` | `RbTorchAI::Tensor#masked_scatter` |
| `at::Tensor::masked_scatter_` | `RbTorchAI::Tensor#masked_scatter_` |
| `at::Tensor::masked_select` | `RbTorchAI::Tensor#masked_select` |
| `at::Tensor::matmul` | `RbTorchAI::Tensor#matmul` |
| `at::Tensor::matrix_H` | `RbTorchAI::Tensor#matrix_H` |
| `at::Tensor::matrix_exp` | `RbTorchAI::Tensor#matrix_exp` |
| `at::Tensor::matrix_power` | `RbTorchAI::Tensor#matrix_power` |
| `at::Tensor::max` | `RbTorchAI::Tensor#max` |
| `at::Tensor::maximum` | `RbTorchAI::Tensor#maximum` |
| `at::Tensor::mean` | `RbTorchAI::Tensor#mean` |
| `at::Tensor::median` | `RbTorchAI::Tensor#median` |
| `at::Tensor::min` | `RbTorchAI::Tensor#min` |
| `at::Tensor::minimum` | `RbTorchAI::Tensor#minimum` |
| `at::Tensor::mm` | `RbTorchAI::Tensor#mm` |
| `at::Tensor::mode` | `RbTorchAI::Tensor#mode` |
| `at::Tensor::moveaxis` | `RbTorchAI::Tensor#moveaxis` |
| `at::Tensor::movedim` | `RbTorchAI::Tensor#movedim` |
| `at::Tensor::msort` | `RbTorchAI::Tensor#msort` |
| `at::Tensor::mul` | `RbTorchAI::Tensor#mul` |
| `at::Tensor::mul_` | `RbTorchAI::Tensor#mul_` |
| `at::Tensor::multinomial` | `RbTorchAI::Tensor#multinomial` |
| `at::Tensor::multinomial_symint` | `RbTorchAI::Tensor#multinomial_symint` |
| `at::Tensor::multiply` | `RbTorchAI::Tensor#multiply` |
| `at::Tensor::multiply_` | `RbTorchAI::Tensor#multiply_` |
| `at::Tensor::mv` | `RbTorchAI::Tensor#mv` |
| `at::Tensor::mvlgamma` | `RbTorchAI::Tensor#mvlgamma` |
| `at::Tensor::mvlgamma_` | `RbTorchAI::Tensor#mvlgamma_` |
| `at::Tensor::nan_to_num` | `RbTorchAI::Tensor#nan_to_num` |
| `at::Tensor::nan_to_num_` | `RbTorchAI::Tensor#nan_to_num_` |
| `at::Tensor::nanmean` | `RbTorchAI::Tensor#nanmean` |
| `at::Tensor::nanmedian` | `RbTorchAI::Tensor#nanmedian` |
| `at::Tensor::nanquantile` | `RbTorchAI::Tensor#nanquantile` |
| `at::Tensor::nansum` | `RbTorchAI::Tensor#nansum` |
| `at::Tensor::narrow` | `RbTorchAI::Tensor#narrow` |
| `at::Tensor::narrow_copy` | `RbTorchAI::Tensor#narrow_copy` |
| `at::Tensor::narrow_copy_symint` | `RbTorchAI::Tensor#narrow_copy_symint` |
| `at::Tensor::narrow_symint` | `RbTorchAI::Tensor#narrow_symint` |
| `at::Tensor::ne` | `RbTorchAI::Tensor#ne` |
| `at::Tensor::ne_` | `RbTorchAI::Tensor#ne_` |
| `at::Tensor::neg` | `RbTorchAI::Tensor#neg` |
| `at::Tensor::neg_` | `RbTorchAI::Tensor#neg_` |
| `at::Tensor::negative` | `RbTorchAI::Tensor#negative` |
| `at::Tensor::negative_` | `RbTorchAI::Tensor#negative_` |
| `at::Tensor::new_empty` | `RbTorchAI::Tensor#new_empty` |
| `at::Tensor::new_empty_strided` | `RbTorchAI::Tensor#new_empty_strided` |
| `at::Tensor::new_empty_strided_symint` | `RbTorchAI::Tensor#new_empty_strided_symint` |
| `at::Tensor::new_empty_symint` | `RbTorchAI::Tensor#new_empty_symint` |
| `at::Tensor::new_full` | `RbTorchAI::Tensor#new_full` |
| `at::Tensor::new_full_symint` | `RbTorchAI::Tensor#new_full_symint` |
| `at::Tensor::new_ones` | `RbTorchAI::Tensor#new_ones` |
| `at::Tensor::new_ones_symint` | `RbTorchAI::Tensor#new_ones_symint` |
| `at::Tensor::new_zeros` | `RbTorchAI::Tensor#new_zeros` |
| `at::Tensor::new_zeros_symint` | `RbTorchAI::Tensor#new_zeros_symint` |
| `at::Tensor::nextafter` | `RbTorchAI::Tensor#nextafter` |
| `at::Tensor::nextafter_` | `RbTorchAI::Tensor#nextafter_` |
| `at::Tensor::nonzero` | `RbTorchAI::Tensor#nonzero` |
| `at::Tensor::nonzero_numpy` | `RbTorchAI::Tensor#nonzero_numpy` |
| `at::Tensor::nonzero_static` | `RbTorchAI::Tensor#nonzero_static` |
| `at::Tensor::nonzero_static_symint` | `RbTorchAI::Tensor#nonzero_static_symint` |
| `at::Tensor::norm` | `RbTorchAI::Tensor#norm` |
| `at::Tensor::normal_` | `RbTorchAI::Tensor#normal_` |
| `at::Tensor::not_equal` | `RbTorchAI::Tensor#not_equal` |
| `at::Tensor::not_equal_` | `RbTorchAI::Tensor#not_equal_` |
| `at::Tensor::numpy_T` | `RbTorchAI::Tensor#numpy_T` |
| `at::Tensor::orgqr` | `RbTorchAI::Tensor#orgqr` |
| `at::Tensor::ormqr` | `RbTorchAI::Tensor#ormqr` |
| `at::Tensor::outer` | `RbTorchAI::Tensor#outer` |
| `at::Tensor::permute` | `RbTorchAI::Tensor#permute` |
| `at::Tensor::pin_memory` | `RbTorchAI::Tensor#pin_memory` |
| `at::Tensor::pinverse` | `RbTorchAI::Tensor#pinverse` |
| `at::Tensor::polygamma` | `RbTorchAI::Tensor#polygamma` |
| `at::Tensor::polygamma_` | `RbTorchAI::Tensor#polygamma_` |
| `at::Tensor::positive` | `RbTorchAI::Tensor#positive` |
| `at::Tensor::pow` | `RbTorchAI::Tensor#pow` |
| `at::Tensor::pow_` | `RbTorchAI::Tensor#pow_` |
| `at::Tensor::prelu` | `RbTorchAI::Tensor#prelu` |
| `at::Tensor::prod` | `RbTorchAI::Tensor#prod` |
| `at::Tensor::put` | `RbTorchAI::Tensor#put` |
| `at::Tensor::put_` | `RbTorchAI::Tensor#put_` |
| `at::Tensor::q_per_channel_axis` | `RbTorchAI::Tensor#q_per_channel_axis` |
| `at::Tensor::q_per_channel_scales` | `RbTorchAI::Tensor#q_per_channel_scales` |
| `at::Tensor::q_per_channel_zero_points` | `RbTorchAI::Tensor#q_per_channel_zero_points` |
| `at::Tensor::q_scale` | `RbTorchAI::Tensor#q_scale` |
| `at::Tensor::q_zero_point` | `RbTorchAI::Tensor#q_zero_point` |
| `at::Tensor::qr` | `RbTorchAI::Tensor#qr` |
| `at::Tensor::qscheme` | `RbTorchAI::Tensor#qscheme` |
| `at::Tensor::quantile` | `RbTorchAI::Tensor#quantile` |
| `at::Tensor::rad2deg` | `RbTorchAI::Tensor#rad2deg` |
| `at::Tensor::rad2deg_` | `RbTorchAI::Tensor#rad2deg_` |
| `at::Tensor::random_` | `RbTorchAI::Tensor#random_` |
| `at::Tensor::ravel` | `RbTorchAI::Tensor#ravel` |
| `at::Tensor::reciprocal` | `RbTorchAI::Tensor#reciprocal` |
| `at::Tensor::reciprocal_` | `RbTorchAI::Tensor#reciprocal_` |
| `at::Tensor::record_stream` | `RbTorchAI::Tensor#record_stream` |
| `at::Tensor::refine_names` | `RbTorchAI::Tensor#refine_names` |
| `at::Tensor::register_hook` | `RbTorchAI::Tensor#register_hook` |
| `at::Tensor::relu` | `RbTorchAI::Tensor#relu` |
| `at::Tensor::relu_` | `RbTorchAI::Tensor#relu_` |
| `at::Tensor::remainder` | `RbTorchAI::Tensor#remainder` |
| `at::Tensor::remainder_` | `RbTorchAI::Tensor#remainder_` |
| `at::Tensor::rename` | `RbTorchAI::Tensor#rename` |
| `at::Tensor::rename_` | `RbTorchAI::Tensor#rename_` |
| `at::Tensor::renorm` | `RbTorchAI::Tensor#renorm` |
| `at::Tensor::renorm_` | `RbTorchAI::Tensor#renorm_` |
| `at::Tensor::repeat` | `RbTorchAI::Tensor#repeat` |
| `at::Tensor::repeat_interleave` | `RbTorchAI::Tensor#repeat_interleave` |
| `at::Tensor::repeat_interleave_symint` | `RbTorchAI::Tensor#repeat_interleave_symint` |
| `at::Tensor::repeat_symint` | `RbTorchAI::Tensor#repeat_symint` |
| `at::Tensor::requires_grad` | `RbTorchAI::Tensor#requires_grad` |
| `at::Tensor::requires_grad_` | `RbTorchAI::Tensor#requires_grad_` |
| `at::Tensor::reshape` | `RbTorchAI::Tensor#reshape` |
| `at::Tensor::reshape_as` | `RbTorchAI::Tensor#reshape_as` |
| `at::Tensor::reshape_symint` | `RbTorchAI::Tensor#reshape_symint` |
| `at::Tensor::resize_` | `RbTorchAI::Tensor#resize_` |
| `at::Tensor::resize__symint` | `RbTorchAI::Tensor#resize__symint` |
| `at::Tensor::resize_as_` | `RbTorchAI::Tensor#resize_as_` |
| `at::Tensor::resize_as_sparse_` | `RbTorchAI::Tensor#resize_as_sparse_` |
| `at::Tensor::resolve_conj` | `RbTorchAI::Tensor#resolve_conj` |
| `at::Tensor::resolve_neg` | `RbTorchAI::Tensor#resolve_neg` |
| `at::Tensor::roll` | `RbTorchAI::Tensor#roll` |
| `at::Tensor::roll_symint` | `RbTorchAI::Tensor#roll_symint` |
| `at::Tensor::rot90` | `RbTorchAI::Tensor#rot90` |
| `at::Tensor::round` | `RbTorchAI::Tensor#round` |
| `at::Tensor::round_` | `RbTorchAI::Tensor#round_` |
| `at::Tensor::row_indices` | `RbTorchAI::Tensor#row_indices` |
| `at::Tensor::rsqrt` | `RbTorchAI::Tensor#rsqrt` |
| `at::Tensor::rsqrt_` | `RbTorchAI::Tensor#rsqrt_` |
| `at::Tensor::scalar_type` | `RbTorchAI::Tensor#scalar_type` |
| `at::Tensor::scatter` | `RbTorchAI::Tensor#scatter` |
| `at::Tensor::scatter_` | `RbTorchAI::Tensor#scatter_` |
| `at::Tensor::scatter_add` | `RbTorchAI::Tensor#scatter_add` |
| `at::Tensor::scatter_add_` | `RbTorchAI::Tensor#scatter_add_` |
| `at::Tensor::scatter_reduce` | `RbTorchAI::Tensor#scatter_reduce` |
| `at::Tensor::scatter_reduce_` | `RbTorchAI::Tensor#scatter_reduce_` |
| `at::Tensor::select` | `RbTorchAI::Tensor#select` |
| `at::Tensor::select_scatter` | `RbTorchAI::Tensor#select_scatter` |
| `at::Tensor::select_scatter_symint` | `RbTorchAI::Tensor#select_scatter_symint` |
| `at::Tensor::select_symint` | `RbTorchAI::Tensor#select_symint` |
| `at::Tensor::set_` | `RbTorchAI::Tensor#set_` |
| `at::Tensor::set__symint` | `RbTorchAI::Tensor#set__symint` |
| `at::Tensor::sgn` | `RbTorchAI::Tensor#sgn` |
| `at::Tensor::sgn_` | `RbTorchAI::Tensor#sgn_` |
| `at::Tensor::sigmoid` | `RbTorchAI::Tensor#sigmoid` |
| `at::Tensor::sigmoid_` | `RbTorchAI::Tensor#sigmoid_` |
| `at::Tensor::sign` | `RbTorchAI::Tensor#sign` |
| `at::Tensor::sign_` | `RbTorchAI::Tensor#sign_` |
| `at::Tensor::signbit` | `RbTorchAI::Tensor#signbit` |
| `at::Tensor::sin` | `RbTorchAI::Tensor#sin` |
| `at::Tensor::sin_` | `RbTorchAI::Tensor#sin_` |
| `at::Tensor::sinc` | `RbTorchAI::Tensor#sinc` |
| `at::Tensor::sinc_` | `RbTorchAI::Tensor#sinc_` |
| `at::Tensor::sinh` | `RbTorchAI::Tensor#sinh` |
| `at::Tensor::sinh_` | `RbTorchAI::Tensor#sinh_` |
| `at::Tensor::size` | `RbTorchAI::Tensor#size` |
| `at::Tensor::sizes` | `RbTorchAI::Tensor#sizes` |
| `at::Tensor::slice` | `RbTorchAI::Tensor#slice` |
| `at::Tensor::slice_inverse` | `RbTorchAI::Tensor#slice_inverse` |
| `at::Tensor::slice_inverse_symint` | `RbTorchAI::Tensor#slice_inverse_symint` |
| `at::Tensor::slice_scatter` | `RbTorchAI::Tensor#slice_scatter` |
| `at::Tensor::slice_scatter_symint` | `RbTorchAI::Tensor#slice_scatter_symint` |
| `at::Tensor::slice_symint` | `RbTorchAI::Tensor#slice_symint` |
| `at::Tensor::slogdet` | `RbTorchAI::Tensor#slogdet` |
| `at::Tensor::smm` | `RbTorchAI::Tensor#smm` |
| `at::Tensor::softmax` | `RbTorchAI::Tensor#softmax` |
| `at::Tensor::sort` | `RbTorchAI::Tensor#sort` |
| `at::Tensor::sparse_dim` | `RbTorchAI::Tensor#sparse_dim` |
| `at::Tensor::sparse_mask` | `RbTorchAI::Tensor#sparse_mask` |
| `at::Tensor::sparse_resize_` | `RbTorchAI::Tensor#sparse_resize_` |
| `at::Tensor::sparse_resize_and_clear_` | `RbTorchAI::Tensor#sparse_resize_and_clear_` |
| `at::Tensor::split` | `RbTorchAI::Tensor#split` |
| `at::Tensor::split_symint` | `RbTorchAI::Tensor#split_symint` |
| `at::Tensor::split_with_sizes` | `RbTorchAI::Tensor#split_with_sizes` |
| `at::Tensor::split_with_sizes_symint` | `RbTorchAI::Tensor#split_with_sizes_symint` |
| `at::Tensor::sqrt` | `RbTorchAI::Tensor#sqrt` |
| `at::Tensor::sqrt_` | `RbTorchAI::Tensor#sqrt_` |
| `at::Tensor::square` | `RbTorchAI::Tensor#square` |
| `at::Tensor::square_` | `RbTorchAI::Tensor#square_` |
| `at::Tensor::squeeze` | `RbTorchAI::Tensor#squeeze` |
| `at::Tensor::squeeze_` | `RbTorchAI::Tensor#squeeze_` |
| `at::Tensor::sspaddmm` | `RbTorchAI::Tensor#sspaddmm` |
| `at::Tensor::std` | `RbTorchAI::Tensor#std` |
| `at::Tensor::stft` | `RbTorchAI::Tensor#stft` |
| `at::Tensor::stride` | `RbTorchAI::Tensor#stride` |
| `at::Tensor::strides` | `RbTorchAI::Tensor#strides` |
| `at::Tensor::sub` | `RbTorchAI::Tensor#sub` |
| `at::Tensor::sub_` | `RbTorchAI::Tensor#sub_` |
| `at::Tensor::subtract` | `RbTorchAI::Tensor#subtract` |
| `at::Tensor::subtract_` | `RbTorchAI::Tensor#subtract_` |
| `at::Tensor::sum` | `RbTorchAI::Tensor#sum` |
| `at::Tensor::sum_to_size` | `RbTorchAI::Tensor#sum_to_size` |
| `at::Tensor::sum_to_size_symint` | `RbTorchAI::Tensor#sum_to_size_symint` |
| `at::Tensor::svd` | `RbTorchAI::Tensor#svd` |
| `at::Tensor::swapaxes` | `RbTorchAI::Tensor#swapaxes` |
| `at::Tensor::swapaxes_` | `RbTorchAI::Tensor#swapaxes_` |
| `at::Tensor::swapdims` | `RbTorchAI::Tensor#swapdims` |
| `at::Tensor::swapdims_` | `RbTorchAI::Tensor#swapdims_` |
| `at::Tensor::t` | `RbTorchAI::Tensor#t` |
| `at::Tensor::t_` | `RbTorchAI::Tensor#t_` |
| `at::Tensor::take` | `RbTorchAI::Tensor#take` |
| `at::Tensor::take_along_dim` | `RbTorchAI::Tensor#take_along_dim` |
| `at::Tensor::tan` | `RbTorchAI::Tensor#tan` |
| `at::Tensor::tan_` | `RbTorchAI::Tensor#tan_` |
| `at::Tensor::tanh` | `RbTorchAI::Tensor#tanh` |
| `at::Tensor::tanh_` | `RbTorchAI::Tensor#tanh_` |
| `at::Tensor::tensor_split` | `RbTorchAI::Tensor#tensor_split` |
| `at::Tensor::tensor_split_symint` | `RbTorchAI::Tensor#tensor_split_symint` |
| `at::Tensor::tile` | `RbTorchAI::Tensor#tile` |
| `at::Tensor::tile_symint` | `RbTorchAI::Tensor#tile_symint` |
| `at::Tensor::to` | `RbTorchAI::Tensor#to` |
| `at::Tensor::to_dense` | `RbTorchAI::Tensor#to_dense` |
| `at::Tensor::to_mkldnn` | `RbTorchAI::Tensor#to_mkldnn` |
| `at::Tensor::to_padded_tensor` | `RbTorchAI::Tensor#to_padded_tensor` |
| `at::Tensor::to_padded_tensor_symint` | `RbTorchAI::Tensor#to_padded_tensor_symint` |
| `at::Tensor::to_sparse` | `RbTorchAI::Tensor#to_sparse` |
| `at::Tensor::to_sparse_bsc` | `RbTorchAI::Tensor#to_sparse_bsc` |
| `at::Tensor::to_sparse_bsr` | `RbTorchAI::Tensor#to_sparse_bsr` |
| `at::Tensor::to_sparse_csc` | `RbTorchAI::Tensor#to_sparse_csc` |
| `at::Tensor::to_sparse_csr` | `RbTorchAI::Tensor#to_sparse_csr` |
| `at::Tensor::topk` | `RbTorchAI::Tensor#topk` |
| `at::Tensor::topk_symint` | `RbTorchAI::Tensor#topk_symint` |
| `at::Tensor::trace` | `RbTorchAI::Tensor#trace` |
| `at::Tensor::transpose` | `RbTorchAI::Tensor#transpose` |
| `at::Tensor::transpose_` | `RbTorchAI::Tensor#transpose_` |
| `at::Tensor::triangular_solve` | `RbTorchAI::Tensor#triangular_solve` |
| `at::Tensor::tril` | `RbTorchAI::Tensor#tril` |
| `at::Tensor::tril_` | `RbTorchAI::Tensor#tril_` |
| `at::Tensor::triu` | `RbTorchAI::Tensor#triu` |
| `at::Tensor::triu_` | `RbTorchAI::Tensor#triu_` |
| `at::Tensor::true_divide` | `RbTorchAI::Tensor#true_divide` |
| `at::Tensor::true_divide_` | `RbTorchAI::Tensor#true_divide_` |
| `at::Tensor::trunc` | `RbTorchAI::Tensor#trunc` |
| `at::Tensor::trunc_` | `RbTorchAI::Tensor#trunc_` |
| `at::Tensor::type_as` | `RbTorchAI::Tensor#type_as` |
| `at::Tensor::unbind` | `RbTorchAI::Tensor#unbind` |
| `at::Tensor::unflatten` | `RbTorchAI::Tensor#unflatten` |
| `at::Tensor::unflatten_symint` | `RbTorchAI::Tensor#unflatten_symint` |
| `at::Tensor::unfold` | `RbTorchAI::Tensor#unfold` |
| `at::Tensor::uniform_` | `RbTorchAI::Tensor#uniform_` |
| `at::Tensor::unsafe_chunk` | `RbTorchAI::Tensor#unsafe_chunk` |
| `at::Tensor::unsafe_split` | `RbTorchAI::Tensor#unsafe_split` |
| `at::Tensor::unsafe_split_symint` | `RbTorchAI::Tensor#unsafe_split_symint` |
| `at::Tensor::unsafe_split_with_sizes` | `RbTorchAI::Tensor#unsafe_split_with_sizes` |
| `at::Tensor::unsafe_split_with_sizes_symint` | `RbTorchAI::Tensor#unsafe_split_with_sizes_symint` |
| `at::Tensor::unsqueeze` | `RbTorchAI::Tensor#unsqueeze` |
| `at::Tensor::unsqueeze_` | `RbTorchAI::Tensor#unsqueeze_` |
| `at::Tensor::values` | `RbTorchAI::Tensor#values` |
| `at::Tensor::var` | `RbTorchAI::Tensor#var` |
| `at::Tensor::vdot` | `RbTorchAI::Tensor#vdot` |
| `at::Tensor::view` | `RbTorchAI::Tensor#view` |
| `at::Tensor::view_as` | `RbTorchAI::Tensor#view_as` |
| `at::Tensor::view_symint` | `RbTorchAI::Tensor#view_symint` |
| `at::Tensor::vsplit` | `RbTorchAI::Tensor#vsplit` |
| `at::Tensor::where` | `RbTorchAI::Tensor#where` |
| `at::Tensor::xlogy` | `RbTorchAI::Tensor#xlogy` |
| `at::Tensor::xlogy_` | `RbTorchAI::Tensor#xlogy_` |
| `at::Tensor::zero_` | `RbTorchAI::Tensor#zero_` |
| `at::abs_` | `RbTorchAI.abs_` |
| `at::abs_out` | `RbTorchAI.abs_out` |
| `at::abs_outf` | `RbTorchAI.abs_outf` |
| `at::absolute_out` | `RbTorchAI.absolute_out` |
| `at::absolute_outf` | `RbTorchAI.absolute_outf` |
| `at::acos_` | `RbTorchAI.acos_` |
| `at::acos_out` | `RbTorchAI.acos_out` |
| `at::acos_outf` | `RbTorchAI.acos_outf` |
| `at::acosh_` | `RbTorchAI.acosh_` |
| `at::acosh_out` | `RbTorchAI.acosh_out` |
| `at::acosh_outf` | `RbTorchAI.acosh_outf` |
| `at::adaptive_avg_pool1d_out` | `RbTorchAI.adaptive_avg_pool1d_out` |
| `at::adaptive_avg_pool1d_outf` | `RbTorchAI.adaptive_avg_pool1d_outf` |
| `at::adaptive_avg_pool2d_out` | `RbTorchAI.adaptive_avg_pool2d_out` |
| `at::adaptive_avg_pool2d_outf` | `RbTorchAI.adaptive_avg_pool2d_outf` |
| `at::adaptive_avg_pool2d_symint_out` | `RbTorchAI.adaptive_avg_pool2d_symint_out` |
| `at::adaptive_avg_pool2d_symint_outf` | `RbTorchAI.adaptive_avg_pool2d_symint_outf` |
| `at::adaptive_avg_pool3d_backward_out` | `RbTorchAI.adaptive_avg_pool3d_backward_out` |
| `at::adaptive_avg_pool3d_backward_outf` | `RbTorchAI.adaptive_avg_pool3d_backward_outf` |
| `at::adaptive_avg_pool3d_out` | `RbTorchAI.adaptive_avg_pool3d_out` |
| `at::adaptive_avg_pool3d_outf` | `RbTorchAI.adaptive_avg_pool3d_outf` |
| `at::adaptive_avg_pool3d_symint_out` | `RbTorchAI.adaptive_avg_pool3d_symint_out` |
| `at::adaptive_avg_pool3d_symint_outf` | `RbTorchAI.adaptive_avg_pool3d_symint_outf` |
| `at::adaptive_max_pool2d_backward_out` | `RbTorchAI.adaptive_max_pool2d_backward_out` |
| `at::adaptive_max_pool2d_backward_outf` | `RbTorchAI.adaptive_max_pool2d_backward_outf` |
| `at::adaptive_max_pool2d_out` | `RbTorchAI.adaptive_max_pool2d_out` |
| `at::adaptive_max_pool2d_outf` | `RbTorchAI.adaptive_max_pool2d_outf` |
| `at::adaptive_max_pool3d_backward_out` | `RbTorchAI.adaptive_max_pool3d_backward_out` |
| `at::adaptive_max_pool3d_backward_outf` | `RbTorchAI.adaptive_max_pool3d_backward_outf` |
| `at::adaptive_max_pool3d_out` | `RbTorchAI.adaptive_max_pool3d_out` |
| `at::adaptive_max_pool3d_outf` | `RbTorchAI.adaptive_max_pool3d_outf` |
| `at::add_out` | `RbTorchAI.add_out` |
| `at::add_outf` | `RbTorchAI.add_outf` |
| `at::addbmm_out` | `RbTorchAI.addbmm_out` |
| `at::addbmm_outf` | `RbTorchAI.addbmm_outf` |
| `at::addcdiv_out` | `RbTorchAI.addcdiv_out` |
| `at::addcdiv_outf` | `RbTorchAI.addcdiv_outf` |
| `at::addcmul_out` | `RbTorchAI.addcmul_out` |
| `at::addcmul_outf` | `RbTorchAI.addcmul_outf` |
| `at::addmm_out` | `RbTorchAI.addmm_out` |
| `at::addmm_outf` | `RbTorchAI.addmm_outf` |
| `at::addmv_` | `RbTorchAI.addmv_` |
| `at::addmv_out` | `RbTorchAI.addmv_out` |
| `at::addmv_outf` | `RbTorchAI.addmv_outf` |
| `at::addr_out` | `RbTorchAI.addr_out` |
| `at::addr_outf` | `RbTorchAI.addr_outf` |
| `at::affine_grid_generator_out` | `RbTorchAI.affine_grid_generator_out` |
| `at::affine_grid_generator_outf` | `RbTorchAI.affine_grid_generator_outf` |
| `at::affine_grid_generator_symint_out` | `RbTorchAI.affine_grid_generator_symint_out` |
| `at::affine_grid_generator_symint_outf` | `RbTorchAI.affine_grid_generator_symint_outf` |
| `at::alias_copy_out` | `RbTorchAI.alias_copy_out` |
| `at::alias_copy_outf` | `RbTorchAI.alias_copy_outf` |
| `at::all_out` | `RbTorchAI.all_out` |
| `at::all_outf` | `RbTorchAI.all_outf` |
| `at::alpha_dropout_` | `RbTorchAI.alpha_dropout_` |
| `at::amax_out` | `RbTorchAI.amax_out` |
| `at::amax_outf` | `RbTorchAI.amax_outf` |
| `at::amin_out` | `RbTorchAI.amin_out` |
| `at::amin_outf` | `RbTorchAI.amin_outf` |
| `at::aminmax_out` | `RbTorchAI.aminmax_out` |
| `at::aminmax_outf` | `RbTorchAI.aminmax_outf` |
| `at::angle_out` | `RbTorchAI.angle_out` |
| `at::angle_outf` | `RbTorchAI.angle_outf` |
| `at::any_out` | `RbTorchAI.any_out` |
| `at::any_outf` | `RbTorchAI.any_outf` |
| `at::arange_out` | `RbTorchAI.arange_out` |
| `at::arange_outf` | `RbTorchAI.arange_outf` |
| `at::arccos_` | `RbTorchAI.arccos_` |
| `at::arccos_out` | `RbTorchAI.arccos_out` |
| `at::arccos_outf` | `RbTorchAI.arccos_outf` |
| `at::arccosh_` | `RbTorchAI.arccosh_` |
| `at::arccosh_out` | `RbTorchAI.arccosh_out` |
| `at::arccosh_outf` | `RbTorchAI.arccosh_outf` |
| `at::arcsin_` | `RbTorchAI.arcsin_` |
| `at::arcsin_out` | `RbTorchAI.arcsin_out` |
| `at::arcsin_outf` | `RbTorchAI.arcsin_outf` |
| `at::arcsinh_` | `RbTorchAI.arcsinh_` |
| `at::arcsinh_out` | `RbTorchAI.arcsinh_out` |
| `at::arcsinh_outf` | `RbTorchAI.arcsinh_outf` |
| `at::arctan2_out` | `RbTorchAI.arctan2_out` |
| `at::arctan2_outf` | `RbTorchAI.arctan2_outf` |
| `at::arctan_` | `RbTorchAI.arctan_` |
| `at::arctan_out` | `RbTorchAI.arctan_out` |
| `at::arctan_outf` | `RbTorchAI.arctan_outf` |
| `at::arctanh_` | `RbTorchAI.arctanh_` |
| `at::arctanh_out` | `RbTorchAI.arctanh_out` |
| `at::arctanh_outf` | `RbTorchAI.arctanh_outf` |
| `at::argmax_out` | `RbTorchAI.argmax_out` |
| `at::argmax_outf` | `RbTorchAI.argmax_outf` |
| `at::argmin_out` | `RbTorchAI.argmin_out` |
| `at::argmin_outf` | `RbTorchAI.argmin_outf` |
| `at::argsort_out` | `RbTorchAI.argsort_out` |
| `at::argsort_outf` | `RbTorchAI.argsort_outf` |
| `at::as_strided_` | `RbTorchAI.as_strided_` |
| `at::as_strided_copy_out` | `RbTorchAI.as_strided_copy_out` |
| `at::as_strided_copy_outf` | `RbTorchAI.as_strided_copy_outf` |
| `at::as_strided_copy_symint_out` | `RbTorchAI.as_strided_copy_symint_out` |
| `at::as_strided_copy_symint_outf` | `RbTorchAI.as_strided_copy_symint_outf` |
| `at::as_strided_scatter_out` | `RbTorchAI.as_strided_scatter_out` |
| `at::as_strided_scatter_outf` | `RbTorchAI.as_strided_scatter_outf` |
| `at::as_strided_scatter_symint_out` | `RbTorchAI.as_strided_scatter_symint_out` |
| `at::as_strided_scatter_symint_outf` | `RbTorchAI.as_strided_scatter_symint_outf` |
| `at::asin_` | `RbTorchAI.asin_` |
| `at::asin_out` | `RbTorchAI.asin_out` |
| `at::asin_outf` | `RbTorchAI.asin_outf` |
| `at::asinh_` | `RbTorchAI.asinh_` |
| `at::asinh_out` | `RbTorchAI.asinh_out` |
| `at::asinh_outf` | `RbTorchAI.asinh_outf` |
| `at::atan2_out` | `RbTorchAI.atan2_out` |
| `at::atan2_outf` | `RbTorchAI.atan2_outf` |
| `at::atan_` | `RbTorchAI.atan_` |
| `at::atan_out` | `RbTorchAI.atan_out` |
| `at::atan_outf` | `RbTorchAI.atan_outf` |
| `at::atanh_` | `RbTorchAI.atanh_` |
| `at::atanh_out` | `RbTorchAI.atanh_out` |
| `at::atanh_outf` | `RbTorchAI.atanh_outf` |
| `at::avg_pool1d_out` | `RbTorchAI.avg_pool1d_out` |
| `at::avg_pool1d_outf` | `RbTorchAI.avg_pool1d_outf` |
| `at::avg_pool2d_backward_out` | `RbTorchAI.avg_pool2d_backward_out` |
| `at::avg_pool2d_backward_outf` | `RbTorchAI.avg_pool2d_backward_outf` |
| `at::avg_pool2d_out` | `RbTorchAI.avg_pool2d_out` |
| `at::avg_pool2d_outf` | `RbTorchAI.avg_pool2d_outf` |
| `at::avg_pool3d_backward_out` | `RbTorchAI.avg_pool3d_backward_out` |
| `at::avg_pool3d_backward_outf` | `RbTorchAI.avg_pool3d_backward_outf` |
| `at::avg_pool3d_out` | `RbTorchAI.avg_pool3d_out` |
| `at::avg_pool3d_outf` | `RbTorchAI.avg_pool3d_outf` |
| `at::baddbmm_out` | `RbTorchAI.baddbmm_out` |
| `at::baddbmm_outf` | `RbTorchAI.baddbmm_outf` |
| `at::bartlett_window_out` | `RbTorchAI.bartlett_window_out` |
| `at::bartlett_window_outf` | `RbTorchAI.bartlett_window_outf` |
| `at::batch_norm_backward_elemt_out` | `RbTorchAI.batch_norm_backward_elemt_out` |
| `at::batch_norm_backward_elemt_outf` | `RbTorchAI.batch_norm_backward_elemt_outf` |
| `at::batch_norm_backward_reduce_out` | `RbTorchAI.batch_norm_backward_reduce_out` |
| `at::batch_norm_backward_reduce_outf` | `RbTorchAI.batch_norm_backward_reduce_outf` |
| `at::batch_norm_elemt_out` | `RbTorchAI.batch_norm_elemt_out` |
| `at::batch_norm_elemt_outf` | `RbTorchAI.batch_norm_elemt_outf` |
| `at::batch_norm_gather_stats_out` | `RbTorchAI.batch_norm_gather_stats_out` |
| `at::batch_norm_gather_stats_outf` | `RbTorchAI.batch_norm_gather_stats_outf` |
| `at::batch_norm_gather_stats_with_counts_out` | `RbTorchAI.batch_norm_gather_stats_with_counts_out` |
| `at::batch_norm_gather_stats_with_counts_outf` | `RbTorchAI.batch_norm_gather_stats_with_counts_outf` |
| `at::batch_norm_stats_out` | `RbTorchAI.batch_norm_stats_out` |
| `at::batch_norm_stats_outf` | `RbTorchAI.batch_norm_stats_outf` |
| `at::batch_norm_update_stats_out` | `RbTorchAI.batch_norm_update_stats_out` |
| `at::batch_norm_update_stats_outf` | `RbTorchAI.batch_norm_update_stats_outf` |
| `at::bernoulli_out` | `RbTorchAI.bernoulli_out` |
| `at::bernoulli_outf` | `RbTorchAI.bernoulli_outf` |
| `at::binary_cross_entropy_backward_out` | `RbTorchAI.binary_cross_entropy_backward_out` |
| `at::binary_cross_entropy_backward_outf` | `RbTorchAI.binary_cross_entropy_backward_outf` |
| `at::binary_cross_entropy_out` | `RbTorchAI.binary_cross_entropy_out` |
| `at::binary_cross_entropy_outf` | `RbTorchAI.binary_cross_entropy_outf` |
| `at::binary_cross_entropy_with_logits_out` | `RbTorchAI.binary_cross_entropy_with_logits_out` |
| `at::binary_cross_entropy_with_logits_outf` | `RbTorchAI.binary_cross_entropy_with_logits_outf` |
| `at::bincount_out` | `RbTorchAI.bincount_out` |
| `at::bincount_outf` | `RbTorchAI.bincount_outf` |
| `at::bincount_symint_out` | `RbTorchAI.bincount_symint_out` |
| `at::bincount_symint_outf` | `RbTorchAI.bincount_symint_outf` |
| `at::binomial_out` | `RbTorchAI.binomial_out` |
| `at::binomial_outf` | `RbTorchAI.binomial_outf` |
| `at::bitwise_and_out` | `RbTorchAI.bitwise_and_out` |
| `at::bitwise_and_outf` | `RbTorchAI.bitwise_and_outf` |
| `at::bitwise_left_shift_out` | `RbTorchAI.bitwise_left_shift_out` |
| `at::bitwise_left_shift_outf` | `RbTorchAI.bitwise_left_shift_outf` |
| `at::bitwise_not_out` | `RbTorchAI.bitwise_not_out` |
| `at::bitwise_not_outf` | `RbTorchAI.bitwise_not_outf` |
| `at::bitwise_or_out` | `RbTorchAI.bitwise_or_out` |
| `at::bitwise_or_outf` | `RbTorchAI.bitwise_or_outf` |
| `at::bitwise_right_shift_out` | `RbTorchAI.bitwise_right_shift_out` |
| `at::bitwise_right_shift_outf` | `RbTorchAI.bitwise_right_shift_outf` |
| `at::bitwise_xor_out` | `RbTorchAI.bitwise_xor_out` |
| `at::bitwise_xor_outf` | `RbTorchAI.bitwise_xor_outf` |
| `at::blackman_window_out` | `RbTorchAI.blackman_window_out` |
| `at::blackman_window_outf` | `RbTorchAI.blackman_window_outf` |
| `at::block_diag_out` | `RbTorchAI.block_diag_out` |
| `at::block_diag_outf` | `RbTorchAI.block_diag_outf` |
| `at::bmm_out` | `RbTorchAI.bmm_out` |
| `at::bmm_outf` | `RbTorchAI.bmm_outf` |
| `at::bucketize_out` | `RbTorchAI.bucketize_out` |
| `at::bucketize_outf` | `RbTorchAI.bucketize_outf` |
| `at::cat_out` | `RbTorchAI.cat_out` |
| `at::cat_outf` | `RbTorchAI.cat_outf` |
| `at::cauchy_out` | `RbTorchAI.cauchy_out` |
| `at::cauchy_outf` | `RbTorchAI.cauchy_outf` |
| `at::ccol_indices_copy_out` | `RbTorchAI.ccol_indices_copy_out` |
| `at::ccol_indices_copy_outf` | `RbTorchAI.ccol_indices_copy_outf` |
| `at::ceil_` | `RbTorchAI.ceil_` |
| `at::ceil_out` | `RbTorchAI.ceil_out` |
| `at::ceil_outf` | `RbTorchAI.ceil_outf` |
| `at::celu_` | `RbTorchAI.celu_` |
| `at::celu_out` | `RbTorchAI.celu_out` |
| `at::celu_outf` | `RbTorchAI.celu_outf` |
| `at::chain_matmul_out` | `RbTorchAI.chain_matmul_out` |
| `at::chain_matmul_outf` | `RbTorchAI.chain_matmul_outf` |
| `at::channel_shuffle_out` | `RbTorchAI.channel_shuffle_out` |
| `at::channel_shuffle_outf` | `RbTorchAI.channel_shuffle_outf` |
| `at::channel_shuffle_symint_out` | `RbTorchAI.channel_shuffle_symint_out` |
| `at::channel_shuffle_symint_outf` | `RbTorchAI.channel_shuffle_symint_outf` |
| `at::cholesky_inverse_out` | `RbTorchAI.cholesky_inverse_out` |
| `at::cholesky_inverse_outf` | `RbTorchAI.cholesky_inverse_outf` |
| `at::cholesky_out` | `RbTorchAI.cholesky_out` |
| `at::cholesky_outf` | `RbTorchAI.cholesky_outf` |
| `at::cholesky_solve_out` | `RbTorchAI.cholesky_solve_out` |
| `at::cholesky_solve_outf` | `RbTorchAI.cholesky_solve_outf` |
| `at::clamp_` | `RbTorchAI.clamp_` |
| `at::clamp_max_` | `RbTorchAI.clamp_max_` |
| `at::clamp_max_out` | `RbTorchAI.clamp_max_out` |
| `at::clamp_max_outf` | `RbTorchAI.clamp_max_outf` |
| `at::clamp_min_` | `RbTorchAI.clamp_min_` |
| `at::clamp_min_out` | `RbTorchAI.clamp_min_out` |
| `at::clamp_min_outf` | `RbTorchAI.clamp_min_outf` |
| `at::clamp_out` | `RbTorchAI.clamp_out` |
| `at::clamp_outf` | `RbTorchAI.clamp_outf` |
| `at::clip_` | `RbTorchAI.clip_` |
| `at::clip_out` | `RbTorchAI.clip_out` |
| `at::clip_outf` | `RbTorchAI.clip_outf` |
| `at::clone_out` | `RbTorchAI.clone_out` |
| `at::clone_outf` | `RbTorchAI.clone_outf` |
| `at::col2im_out` | `RbTorchAI.col2im_out` |
| `at::col2im_outf` | `RbTorchAI.col2im_outf` |
| `at::col2im_symint_out` | `RbTorchAI.col2im_symint_out` |
| `at::col2im_symint_outf` | `RbTorchAI.col2im_symint_outf` |
| `at::col_indices_copy_out` | `RbTorchAI.col_indices_copy_out` |
| `at::col_indices_copy_outf` | `RbTorchAI.col_indices_copy_outf` |
| `at::column_stack_out` | `RbTorchAI.column_stack_out` |
| `at::column_stack_outf` | `RbTorchAI.column_stack_outf` |
| `at::complex_out` | `RbTorchAI.complex_out` |
| `at::complex_outf` | `RbTorchAI.complex_outf` |
| `at::concat_out` | `RbTorchAI.concat_out` |
| `at::concat_outf` | `RbTorchAI.concat_outf` |
| `at::concatenate_out` | `RbTorchAI.concatenate_out` |
| `at::concatenate_outf` | `RbTorchAI.concatenate_outf` |
| `at::conj_physical_` | `RbTorchAI.conj_physical_` |
| `at::conj_physical_out` | `RbTorchAI.conj_physical_out` |
| `at::conj_physical_outf` | `RbTorchAI.conj_physical_outf` |
| `at::constant_pad_nd_out` | `RbTorchAI.constant_pad_nd_out` |
| `at::constant_pad_nd_outf` | `RbTorchAI.constant_pad_nd_outf` |
| `at::constant_pad_nd_symint_out` | `RbTorchAI.constant_pad_nd_symint_out` |
| `at::constant_pad_nd_symint_outf` | `RbTorchAI.constant_pad_nd_symint_outf` |
| `at::conv_depthwise3d_out` | `RbTorchAI.conv_depthwise3d_out` |
| `at::conv_depthwise3d_outf` | `RbTorchAI.conv_depthwise3d_outf` |
| `at::conv_depthwise3d_symint_out` | `RbTorchAI.conv_depthwise3d_symint_out` |
| `at::conv_depthwise3d_symint_outf` | `RbTorchAI.conv_depthwise3d_symint_outf` |
| `at::conv_tbc_out` | `RbTorchAI.conv_tbc_out` |
| `at::conv_tbc_outf` | `RbTorchAI.conv_tbc_outf` |
| `at::convolution_backward_out` | `RbTorchAI.convolution_backward_out` |
| `at::convolution_backward_outf` | `RbTorchAI.convolution_backward_outf` |
| `at::convolution_backward_overrideable_out` | `RbTorchAI.convolution_backward_overrideable_out` |
| `at::convolution_backward_overrideable_outf` | `RbTorchAI.convolution_backward_overrideable_outf` |
| `at::convolution_backward_overrideable_symint_out` | `RbTorchAI.convolution_backward_overrideable_symint_out` |
| `at::convolution_backward_overrideable_symint_outf` | `RbTorchAI.convolution_backward_overrideable_symint_outf` |
| `at::convolution_backward_symint_out` | `RbTorchAI.convolution_backward_symint_out` |
| `at::convolution_backward_symint_outf` | `RbTorchAI.convolution_backward_symint_outf` |
| `at::convolution_out` | `RbTorchAI.convolution_out` |
| `at::convolution_outf` | `RbTorchAI.convolution_outf` |
| `at::convolution_overrideable_out` | `RbTorchAI.convolution_overrideable_out` |
| `at::convolution_overrideable_outf` | `RbTorchAI.convolution_overrideable_outf` |
| `at::convolution_overrideable_symint_out` | `RbTorchAI.convolution_overrideable_symint_out` |
| `at::convolution_overrideable_symint_outf` | `RbTorchAI.convolution_overrideable_symint_outf` |
| `at::convolution_symint_out` | `RbTorchAI.convolution_symint_out` |
| `at::convolution_symint_outf` | `RbTorchAI.convolution_symint_outf` |
| `at::copy_out` | `RbTorchAI.copy_out` |
| `at::copy_outf` | `RbTorchAI.copy_outf` |
| `at::copy_sparse_to_sparse_` | `RbTorchAI.copy_sparse_to_sparse_` |
| `at::copy_sparse_to_sparse_out` | `RbTorchAI.copy_sparse_to_sparse_out` |
| `at::copy_sparse_to_sparse_outf` | `RbTorchAI.copy_sparse_to_sparse_outf` |
| `at::copysign_out` | `RbTorchAI.copysign_out` |
| `at::copysign_outf` | `RbTorchAI.copysign_outf` |
| `at::cos_` | `RbTorchAI.cos_` |
| `at::cos_out` | `RbTorchAI.cos_out` |
| `at::cos_outf` | `RbTorchAI.cos_outf` |
| `at::cosh_` | `RbTorchAI.cosh_` |
| `at::cosh_out` | `RbTorchAI.cosh_out` |
| `at::cosh_outf` | `RbTorchAI.cosh_outf` |
| `at::count_nonzero_out` | `RbTorchAI.count_nonzero_out` |
| `at::count_nonzero_outf` | `RbTorchAI.count_nonzero_outf` |
| `at::cross_out` | `RbTorchAI.cross_out` |
| `at::cross_outf` | `RbTorchAI.cross_outf` |
| `at::crow_indices_copy_out` | `RbTorchAI.crow_indices_copy_out` |
| `at::crow_indices_copy_outf` | `RbTorchAI.crow_indices_copy_outf` |
| `at::cudnn_affine_grid_generator_backward_out` | `RbTorchAI.cudnn_affine_grid_generator_backward_out` |
| `at::cudnn_affine_grid_generator_backward_outf` | `RbTorchAI.cudnn_affine_grid_generator_backward_outf` |
| `at::cudnn_affine_grid_generator_out` | `RbTorchAI.cudnn_affine_grid_generator_out` |
| `at::cudnn_affine_grid_generator_outf` | `RbTorchAI.cudnn_affine_grid_generator_outf` |
| `at::cudnn_batch_norm_backward_out` | `RbTorchAI.cudnn_batch_norm_backward_out` |
| `at::cudnn_batch_norm_backward_outf` | `RbTorchAI.cudnn_batch_norm_backward_outf` |
| `at::cudnn_batch_norm_out` | `RbTorchAI.cudnn_batch_norm_out` |
| `at::cudnn_batch_norm_outf` | `RbTorchAI.cudnn_batch_norm_outf` |
| `at::cudnn_convolution_add_relu_out` | `RbTorchAI.cudnn_convolution_add_relu_out` |
| `at::cudnn_convolution_add_relu_outf` | `RbTorchAI.cudnn_convolution_add_relu_outf` |
| `at::cudnn_convolution_add_relu_symint_out` | `RbTorchAI.cudnn_convolution_add_relu_symint_out` |
| `at::cudnn_convolution_add_relu_symint_outf` | `RbTorchAI.cudnn_convolution_add_relu_symint_outf` |
| `at::cudnn_convolution_out` | `RbTorchAI.cudnn_convolution_out` |
| `at::cudnn_convolution_outf` | `RbTorchAI.cudnn_convolution_outf` |
| `at::cudnn_convolution_relu_out` | `RbTorchAI.cudnn_convolution_relu_out` |
| `at::cudnn_convolution_relu_outf` | `RbTorchAI.cudnn_convolution_relu_outf` |
| `at::cudnn_convolution_relu_symint_out` | `RbTorchAI.cudnn_convolution_relu_symint_out` |
| `at::cudnn_convolution_relu_symint_outf` | `RbTorchAI.cudnn_convolution_relu_symint_outf` |
| `at::cudnn_convolution_symint_out` | `RbTorchAI.cudnn_convolution_symint_out` |
| `at::cudnn_convolution_symint_outf` | `RbTorchAI.cudnn_convolution_symint_outf` |
| `at::cudnn_convolution_transpose_out` | `RbTorchAI.cudnn_convolution_transpose_out` |
| `at::cudnn_convolution_transpose_outf` | `RbTorchAI.cudnn_convolution_transpose_outf` |
| `at::cudnn_convolution_transpose_symint_out` | `RbTorchAI.cudnn_convolution_transpose_symint_out` |
| `at::cudnn_convolution_transpose_symint_outf` | `RbTorchAI.cudnn_convolution_transpose_symint_outf` |
| `at::cudnn_grid_sampler_backward_out` | `RbTorchAI.cudnn_grid_sampler_backward_out` |
| `at::cudnn_grid_sampler_backward_outf` | `RbTorchAI.cudnn_grid_sampler_backward_outf` |
| `at::cudnn_grid_sampler_out` | `RbTorchAI.cudnn_grid_sampler_out` |
| `at::cudnn_grid_sampler_outf` | `RbTorchAI.cudnn_grid_sampler_outf` |
| `at::cummax_out` | `RbTorchAI.cummax_out` |
| `at::cummax_outf` | `RbTorchAI.cummax_outf` |
| `at::cummin_out` | `RbTorchAI.cummin_out` |
| `at::cummin_outf` | `RbTorchAI.cummin_outf` |
| `at::cumprod_out` | `RbTorchAI.cumprod_out` |
| `at::cumprod_outf` | `RbTorchAI.cumprod_outf` |
| `at::cumsum_out` | `RbTorchAI.cumsum_out` |
| `at::cumsum_outf` | `RbTorchAI.cumsum_outf` |
| `at::deg2rad_` | `RbTorchAI.deg2rad_` |
| `at::deg2rad_out` | `RbTorchAI.deg2rad_out` |
| `at::deg2rad_outf` | `RbTorchAI.deg2rad_outf` |
| `at::dequantize_out` | `RbTorchAI.dequantize_out` |
| `at::dequantize_outf` | `RbTorchAI.dequantize_outf` |
| `at::detach_` | `RbTorchAI.detach_` |
| `at::detach_copy_out` | `RbTorchAI.detach_copy_out` |
| `at::detach_copy_outf` | `RbTorchAI.detach_copy_outf` |
| `at::diag_embed_out` | `RbTorchAI.diag_embed_out` |
| `at::diag_embed_outf` | `RbTorchAI.diag_embed_outf` |
| `at::diag_out` | `RbTorchAI.diag_out` |
| `at::diag_outf` | `RbTorchAI.diag_outf` |
| `at::diagonal_backward_out` | `RbTorchAI.diagonal_backward_out` |
| `at::diagonal_backward_outf` | `RbTorchAI.diagonal_backward_outf` |
| `at::diagonal_backward_symint_out` | `RbTorchAI.diagonal_backward_symint_out` |
| `at::diagonal_backward_symint_outf` | `RbTorchAI.diagonal_backward_symint_outf` |
| `at::diagonal_copy_out` | `RbTorchAI.diagonal_copy_out` |
| `at::diagonal_copy_outf` | `RbTorchAI.diagonal_copy_outf` |
| `at::diagonal_scatter_out` | `RbTorchAI.diagonal_scatter_out` |
| `at::diagonal_scatter_outf` | `RbTorchAI.diagonal_scatter_outf` |
| `at::diff_out` | `RbTorchAI.diff_out` |
| `at::diff_outf` | `RbTorchAI.diff_outf` |
| `at::digamma_out` | `RbTorchAI.digamma_out` |
| `at::digamma_outf` | `RbTorchAI.digamma_outf` |
| `at::dist_out` | `RbTorchAI.dist_out` |
| `at::dist_outf` | `RbTorchAI.dist_outf` |
| `at::div_out` | `RbTorchAI.div_out` |
| `at::div_outf` | `RbTorchAI.div_outf` |
| `at::divide_out` | `RbTorchAI.divide_out` |
| `at::divide_outf` | `RbTorchAI.divide_outf` |
| `at::dot_out` | `RbTorchAI.dot_out` |
| `at::dot_outf` | `RbTorchAI.dot_outf` |
| `at::dropout_` | `RbTorchAI.dropout_` |
| `at::dstack_out` | `RbTorchAI.dstack_out` |
| `at::dstack_outf` | `RbTorchAI.dstack_outf` |
| `at::elu_` | `RbTorchAI.elu_` |
| `at::elu_backward_out` | `RbTorchAI.elu_backward_out` |
| `at::elu_backward_outf` | `RbTorchAI.elu_backward_outf` |
| `at::elu_out` | `RbTorchAI.elu_out` |
| `at::elu_outf` | `RbTorchAI.elu_outf` |
| `at::embedding_dense_backward_out` | `RbTorchAI.embedding_dense_backward_out` |
| `at::embedding_dense_backward_outf` | `RbTorchAI.embedding_dense_backward_outf` |
| `at::embedding_dense_backward_symint_out` | `RbTorchAI.embedding_dense_backward_symint_out` |
| `at::embedding_dense_backward_symint_outf` | `RbTorchAI.embedding_dense_backward_symint_outf` |
| `at::embedding_out` | `RbTorchAI.embedding_out` |
| `at::embedding_outf` | `RbTorchAI.embedding_outf` |
| `at::embedding_renorm_` | `RbTorchAI.embedding_renorm_` |
| `at::embedding_renorm_out` | `RbTorchAI.embedding_renorm_out` |
| `at::embedding_renorm_outf` | `RbTorchAI.embedding_renorm_outf` |
| `at::embedding_symint_out` | `RbTorchAI.embedding_symint_out` |
| `at::embedding_symint_outf` | `RbTorchAI.embedding_symint_outf` |
| `at::empty_like_out` | `RbTorchAI.empty_like_out` |
| `at::empty_like_outf` | `RbTorchAI.empty_like_outf` |
| `at::empty_out` | `RbTorchAI.empty_out` |
| `at::empty_outf` | `RbTorchAI.empty_outf` |
| `at::empty_permuted_out` | `RbTorchAI.empty_permuted_out` |
| `at::empty_permuted_outf` | `RbTorchAI.empty_permuted_outf` |
| `at::empty_permuted_symint_out` | `RbTorchAI.empty_permuted_symint_out` |
| `at::empty_permuted_symint_outf` | `RbTorchAI.empty_permuted_symint_outf` |
| `at::empty_quantized_out` | `RbTorchAI.empty_quantized_out` |
| `at::empty_quantized_outf` | `RbTorchAI.empty_quantized_outf` |
| `at::empty_strided_out` | `RbTorchAI.empty_strided_out` |
| `at::empty_strided_outf` | `RbTorchAI.empty_strided_outf` |
| `at::empty_strided_symint_out` | `RbTorchAI.empty_strided_symint_out` |
| `at::empty_strided_symint_outf` | `RbTorchAI.empty_strided_symint_outf` |
| `at::empty_symint_out` | `RbTorchAI.empty_symint_out` |
| `at::empty_symint_outf` | `RbTorchAI.empty_symint_outf` |
| `at::eq_out` | `RbTorchAI.eq_out` |
| `at::eq_outf` | `RbTorchAI.eq_outf` |
| `at::erf_` | `RbTorchAI.erf_` |
| `at::erf_out` | `RbTorchAI.erf_out` |
| `at::erf_outf` | `RbTorchAI.erf_outf` |
| `at::erfc_` | `RbTorchAI.erfc_` |
| `at::erfc_out` | `RbTorchAI.erfc_out` |
| `at::erfc_outf` | `RbTorchAI.erfc_outf` |
| `at::erfinv_out` | `RbTorchAI.erfinv_out` |
| `at::erfinv_outf` | `RbTorchAI.erfinv_outf` |
| `at::exp2_` | `RbTorchAI.exp2_` |
| `at::exp2_out` | `RbTorchAI.exp2_out` |
| `at::exp2_outf` | `RbTorchAI.exp2_outf` |
| `at::exp_` | `RbTorchAI.exp_` |
| `at::exp_out` | `RbTorchAI.exp_out` |
| `at::exp_outf` | `RbTorchAI.exp_outf` |
| `at::expand_copy_out` | `RbTorchAI.expand_copy_out` |
| `at::expand_copy_outf` | `RbTorchAI.expand_copy_outf` |
| `at::expand_copy_symint_out` | `RbTorchAI.expand_copy_symint_out` |
| `at::expand_copy_symint_outf` | `RbTorchAI.expand_copy_symint_outf` |
| `at::expm1_` | `RbTorchAI.expm1_` |
| `at::expm1_out` | `RbTorchAI.expm1_out` |
| `at::expm1_outf` | `RbTorchAI.expm1_outf` |
| `at::exponential_out` | `RbTorchAI.exponential_out` |
| `at::exponential_outf` | `RbTorchAI.exponential_outf` |
| `at::eye_out` | `RbTorchAI.eye_out` |
| `at::eye_outf` | `RbTorchAI.eye_outf` |
| `at::eye_symint_out` | `RbTorchAI.eye_symint_out` |
| `at::eye_symint_outf` | `RbTorchAI.eye_symint_outf` |
| `at::fake_quantize_per_channel_affine_cachemask_out` | `RbTorchAI.fake_quantize_per_channel_affine_cachemask_out` |
| `at::fake_quantize_per_channel_affine_cachemask_outf` | `RbTorchAI.fake_quantize_per_channel_affine_cachemask_outf` |
| `at::fake_quantize_per_tensor_affine_cachemask_out` | `RbTorchAI.fake_quantize_per_tensor_affine_cachemask_out` |
| `at::fake_quantize_per_tensor_affine_cachemask_outf` | `RbTorchAI.fake_quantize_per_tensor_affine_cachemask_outf` |
| `at::feature_alpha_dropout_` | `RbTorchAI.feature_alpha_dropout_` |
| `at::feature_dropout_` | `RbTorchAI.feature_dropout_` |
| `at::fft_fft2_out` | `RbTorchAI.fft_fft2_out` |
| `at::fft_fft2_outf` | `RbTorchAI.fft_fft2_outf` |
| `at::fft_fft2_symint_out` | `RbTorchAI.fft_fft2_symint_out` |
| `at::fft_fft2_symint_outf` | `RbTorchAI.fft_fft2_symint_outf` |
| `at::fft_fft_out` | `RbTorchAI.fft_fft_out` |
| `at::fft_fft_outf` | `RbTorchAI.fft_fft_outf` |
| `at::fft_fft_symint_out` | `RbTorchAI.fft_fft_symint_out` |
| `at::fft_fft_symint_outf` | `RbTorchAI.fft_fft_symint_outf` |
| `at::fft_fftfreq_out` | `RbTorchAI.fft_fftfreq_out` |
| `at::fft_fftfreq_outf` | `RbTorchAI.fft_fftfreq_outf` |
| `at::fft_fftn_out` | `RbTorchAI.fft_fftn_out` |
| `at::fft_fftn_outf` | `RbTorchAI.fft_fftn_outf` |
| `at::fft_fftn_symint_out` | `RbTorchAI.fft_fftn_symint_out` |
| `at::fft_fftn_symint_outf` | `RbTorchAI.fft_fftn_symint_outf` |
| `at::fft_hfft2_out` | `RbTorchAI.fft_hfft2_out` |
| `at::fft_hfft2_outf` | `RbTorchAI.fft_hfft2_outf` |
| `at::fft_hfft2_symint_out` | `RbTorchAI.fft_hfft2_symint_out` |
| `at::fft_hfft2_symint_outf` | `RbTorchAI.fft_hfft2_symint_outf` |
| `at::fft_hfft_out` | `RbTorchAI.fft_hfft_out` |
| `at::fft_hfft_outf` | `RbTorchAI.fft_hfft_outf` |
| `at::fft_hfft_symint_out` | `RbTorchAI.fft_hfft_symint_out` |
| `at::fft_hfft_symint_outf` | `RbTorchAI.fft_hfft_symint_outf` |
| `at::fft_hfftn_out` | `RbTorchAI.fft_hfftn_out` |
| `at::fft_hfftn_outf` | `RbTorchAI.fft_hfftn_outf` |
| `at::fft_hfftn_symint_out` | `RbTorchAI.fft_hfftn_symint_out` |
| `at::fft_hfftn_symint_outf` | `RbTorchAI.fft_hfftn_symint_outf` |
| `at::fft_ifft2_out` | `RbTorchAI.fft_ifft2_out` |
| `at::fft_ifft2_outf` | `RbTorchAI.fft_ifft2_outf` |
| `at::fft_ifft2_symint_out` | `RbTorchAI.fft_ifft2_symint_out` |
| `at::fft_ifft2_symint_outf` | `RbTorchAI.fft_ifft2_symint_outf` |
| `at::fft_ifft_out` | `RbTorchAI.fft_ifft_out` |
| `at::fft_ifft_outf` | `RbTorchAI.fft_ifft_outf` |
| `at::fft_ifft_symint_out` | `RbTorchAI.fft_ifft_symint_out` |
| `at::fft_ifft_symint_outf` | `RbTorchAI.fft_ifft_symint_outf` |
| `at::fft_ifftn_out` | `RbTorchAI.fft_ifftn_out` |
| `at::fft_ifftn_outf` | `RbTorchAI.fft_ifftn_outf` |
| `at::fft_ifftn_symint_out` | `RbTorchAI.fft_ifftn_symint_out` |
| `at::fft_ifftn_symint_outf` | `RbTorchAI.fft_ifftn_symint_outf` |
| `at::fft_ihfft2_out` | `RbTorchAI.fft_ihfft2_out` |
| `at::fft_ihfft2_outf` | `RbTorchAI.fft_ihfft2_outf` |
| `at::fft_ihfft2_symint_out` | `RbTorchAI.fft_ihfft2_symint_out` |
| `at::fft_ihfft2_symint_outf` | `RbTorchAI.fft_ihfft2_symint_outf` |
| `at::fft_ihfft_out` | `RbTorchAI.fft_ihfft_out` |
| `at::fft_ihfft_outf` | `RbTorchAI.fft_ihfft_outf` |
| `at::fft_ihfft_symint_out` | `RbTorchAI.fft_ihfft_symint_out` |
| `at::fft_ihfft_symint_outf` | `RbTorchAI.fft_ihfft_symint_outf` |
| `at::fft_ihfftn_out` | `RbTorchAI.fft_ihfftn_out` |
| `at::fft_ihfftn_outf` | `RbTorchAI.fft_ihfftn_outf` |
| `at::fft_ihfftn_symint_out` | `RbTorchAI.fft_ihfftn_symint_out` |
| `at::fft_ihfftn_symint_outf` | `RbTorchAI.fft_ihfftn_symint_outf` |
| `at::fft_irfft2_out` | `RbTorchAI.fft_irfft2_out` |
| `at::fft_irfft2_outf` | `RbTorchAI.fft_irfft2_outf` |
| `at::fft_irfft2_symint_out` | `RbTorchAI.fft_irfft2_symint_out` |
| `at::fft_irfft2_symint_outf` | `RbTorchAI.fft_irfft2_symint_outf` |
| `at::fft_irfft_out` | `RbTorchAI.fft_irfft_out` |
| `at::fft_irfft_outf` | `RbTorchAI.fft_irfft_outf` |
| `at::fft_irfft_symint_out` | `RbTorchAI.fft_irfft_symint_out` |
| `at::fft_irfft_symint_outf` | `RbTorchAI.fft_irfft_symint_outf` |
| `at::fft_irfftn_out` | `RbTorchAI.fft_irfftn_out` |
| `at::fft_irfftn_outf` | `RbTorchAI.fft_irfftn_outf` |
| `at::fft_irfftn_symint_out` | `RbTorchAI.fft_irfftn_symint_out` |
| `at::fft_irfftn_symint_outf` | `RbTorchAI.fft_irfftn_symint_outf` |
| `at::fft_rfft2_out` | `RbTorchAI.fft_rfft2_out` |
| `at::fft_rfft2_outf` | `RbTorchAI.fft_rfft2_outf` |
| `at::fft_rfft2_symint_out` | `RbTorchAI.fft_rfft2_symint_out` |
| `at::fft_rfft2_symint_outf` | `RbTorchAI.fft_rfft2_symint_outf` |
| `at::fft_rfft_out` | `RbTorchAI.fft_rfft_out` |
| `at::fft_rfft_outf` | `RbTorchAI.fft_rfft_outf` |
| `at::fft_rfft_symint_out` | `RbTorchAI.fft_rfft_symint_out` |
| `at::fft_rfft_symint_outf` | `RbTorchAI.fft_rfft_symint_outf` |
| `at::fft_rfftfreq_out` | `RbTorchAI.fft_rfftfreq_out` |
| `at::fft_rfftfreq_outf` | `RbTorchAI.fft_rfftfreq_outf` |
| `at::fft_rfftn_out` | `RbTorchAI.fft_rfftn_out` |
| `at::fft_rfftn_outf` | `RbTorchAI.fft_rfftn_outf` |
| `at::fft_rfftn_symint_out` | `RbTorchAI.fft_rfftn_symint_out` |
| `at::fft_rfftn_symint_outf` | `RbTorchAI.fft_rfftn_symint_outf` |
| `at::fill_` | `RbTorchAI.fill_` |
| `at::fill_out` | `RbTorchAI.fill_out` |
| `at::fill_outf` | `RbTorchAI.fill_outf` |
| `at::fix_` | `RbTorchAI.fix_` |
| `at::fix_out` | `RbTorchAI.fix_out` |
| `at::fix_outf` | `RbTorchAI.fix_outf` |
| `at::flip_out` | `RbTorchAI.flip_out` |
| `at::flip_outf` | `RbTorchAI.flip_outf` |
| `at::float_power_out` | `RbTorchAI.float_power_out` |
| `at::float_power_outf` | `RbTorchAI.float_power_outf` |
| `at::floor_` | `RbTorchAI.floor_` |
| `at::floor_divide_out` | `RbTorchAI.floor_divide_out` |
| `at::floor_divide_outf` | `RbTorchAI.floor_divide_outf` |
| `at::floor_out` | `RbTorchAI.floor_out` |
| `at::floor_outf` | `RbTorchAI.floor_outf` |
| `at::fmax_out` | `RbTorchAI.fmax_out` |
| `at::fmax_outf` | `RbTorchAI.fmax_outf` |
| `at::fmin_out` | `RbTorchAI.fmin_out` |
| `at::fmin_outf` | `RbTorchAI.fmin_outf` |
| `at::fmod_out` | `RbTorchAI.fmod_out` |
| `at::fmod_outf` | `RbTorchAI.fmod_outf` |
| `at::frac_` | `RbTorchAI.frac_` |
| `at::frac_out` | `RbTorchAI.frac_out` |
| `at::frac_outf` | `RbTorchAI.frac_outf` |
| `at::fractional_max_pool2d_backward_out` | `RbTorchAI.fractional_max_pool2d_backward_out` |
| `at::fractional_max_pool2d_backward_outf` | `RbTorchAI.fractional_max_pool2d_backward_outf` |
| `at::fractional_max_pool2d_out` | `RbTorchAI.fractional_max_pool2d_out` |
| `at::fractional_max_pool2d_outf` | `RbTorchAI.fractional_max_pool2d_outf` |
| `at::fractional_max_pool3d_backward_out` | `RbTorchAI.fractional_max_pool3d_backward_out` |
| `at::fractional_max_pool3d_backward_outf` | `RbTorchAI.fractional_max_pool3d_backward_outf` |
| `at::fractional_max_pool3d_out` | `RbTorchAI.fractional_max_pool3d_out` |
| `at::fractional_max_pool3d_outf` | `RbTorchAI.fractional_max_pool3d_outf` |
| `at::frexp_out` | `RbTorchAI.frexp_out` |
| `at::frexp_outf` | `RbTorchAI.frexp_outf` |
| `at::frobenius_norm_out` | `RbTorchAI.frobenius_norm_out` |
| `at::frobenius_norm_outf` | `RbTorchAI.frobenius_norm_outf` |
| `at::from_file_out` | `RbTorchAI.from_file_out` |
| `at::from_file_outf` | `RbTorchAI.from_file_outf` |
| `at::full_like_out` | `RbTorchAI.full_like_out` |
| `at::full_like_outf` | `RbTorchAI.full_like_outf` |
| `at::full_out` | `RbTorchAI.full_out` |
| `at::full_outf` | `RbTorchAI.full_outf` |
| `at::full_symint_out` | `RbTorchAI.full_symint_out` |
| `at::full_symint_outf` | `RbTorchAI.full_symint_outf` |
| `at::gather_out` | `RbTorchAI.gather_out` |
| `at::gather_outf` | `RbTorchAI.gather_outf` |
| `at::gcd_` | `RbTorchAI.gcd_` |
| `at::gcd_out` | `RbTorchAI.gcd_out` |
| `at::gcd_outf` | `RbTorchAI.gcd_outf` |
| `at::ge_out` | `RbTorchAI.ge_out` |
| `at::ge_outf` | `RbTorchAI.ge_outf` |
| `at::gelu_` | `RbTorchAI.gelu_` |
| `at::gelu_backward_out` | `RbTorchAI.gelu_backward_out` |
| `at::gelu_backward_outf` | `RbTorchAI.gelu_backward_outf` |
| `at::gelu_out` | `RbTorchAI.gelu_out` |
| `at::gelu_outf` | `RbTorchAI.gelu_outf` |
| `at::geometric_out` | `RbTorchAI.geometric_out` |
| `at::geometric_outf` | `RbTorchAI.geometric_outf` |
| `at::geqrf_out` | `RbTorchAI.geqrf_out` |
| `at::geqrf_outf` | `RbTorchAI.geqrf_outf` |
| `at::ger_out` | `RbTorchAI.ger_out` |
| `at::ger_outf` | `RbTorchAI.ger_outf` |
| `at::glu_backward_jvp_out` | `RbTorchAI.glu_backward_jvp_out` |
| `at::glu_backward_jvp_outf` | `RbTorchAI.glu_backward_jvp_outf` |
| `at::glu_backward_out` | `RbTorchAI.glu_backward_out` |
| `at::glu_backward_outf` | `RbTorchAI.glu_backward_outf` |
| `at::glu_jvp_out` | `RbTorchAI.glu_jvp_out` |
| `at::glu_jvp_outf` | `RbTorchAI.glu_jvp_outf` |
| `at::glu_out` | `RbTorchAI.glu_out` |
| `at::glu_outf` | `RbTorchAI.glu_outf` |
| `at::greater_equal_out` | `RbTorchAI.greater_equal_out` |
| `at::greater_equal_outf` | `RbTorchAI.greater_equal_outf` |
| `at::greater_out` | `RbTorchAI.greater_out` |
| `at::greater_outf` | `RbTorchAI.greater_outf` |
| `at::grid_sampler_2d_backward_out` | `RbTorchAI.grid_sampler_2d_backward_out` |
| `at::grid_sampler_2d_backward_outf` | `RbTorchAI.grid_sampler_2d_backward_outf` |
| `at::grid_sampler_2d_out` | `RbTorchAI.grid_sampler_2d_out` |
| `at::grid_sampler_2d_outf` | `RbTorchAI.grid_sampler_2d_outf` |
| `at::grid_sampler_3d_backward_out` | `RbTorchAI.grid_sampler_3d_backward_out` |
| `at::grid_sampler_3d_backward_outf` | `RbTorchAI.grid_sampler_3d_backward_outf` |
| `at::grid_sampler_3d_out` | `RbTorchAI.grid_sampler_3d_out` |
| `at::grid_sampler_3d_outf` | `RbTorchAI.grid_sampler_3d_outf` |
| `at::gt_out` | `RbTorchAI.gt_out` |
| `at::gt_outf` | `RbTorchAI.gt_outf` |
| `at::hamming_window_out` | `RbTorchAI.hamming_window_out` |
| `at::hamming_window_outf` | `RbTorchAI.hamming_window_outf` |
| `at::hann_window_out` | `RbTorchAI.hann_window_out` |
| `at::hann_window_outf` | `RbTorchAI.hann_window_outf` |
| `at::hardshrink_backward_out` | `RbTorchAI.hardshrink_backward_out` |
| `at::hardshrink_backward_outf` | `RbTorchAI.hardshrink_backward_outf` |
| `at::hardshrink_out` | `RbTorchAI.hardshrink_out` |
| `at::hardshrink_outf` | `RbTorchAI.hardshrink_outf` |
| `at::hardsigmoid_` | `RbTorchAI.hardsigmoid_` |
| `at::hardsigmoid_backward_out` | `RbTorchAI.hardsigmoid_backward_out` |
| `at::hardsigmoid_backward_outf` | `RbTorchAI.hardsigmoid_backward_outf` |
| `at::hardsigmoid_out` | `RbTorchAI.hardsigmoid_out` |
| `at::hardsigmoid_outf` | `RbTorchAI.hardsigmoid_outf` |
| `at::hardswish_` | `RbTorchAI.hardswish_` |
| `at::hardswish_backward_out` | `RbTorchAI.hardswish_backward_out` |
| `at::hardswish_backward_outf` | `RbTorchAI.hardswish_backward_outf` |
| `at::hardswish_out` | `RbTorchAI.hardswish_out` |
| `at::hardswish_outf` | `RbTorchAI.hardswish_outf` |
| `at::hardtanh_` | `RbTorchAI.hardtanh_` |
| `at::hardtanh_backward_out` | `RbTorchAI.hardtanh_backward_out` |
| `at::hardtanh_backward_outf` | `RbTorchAI.hardtanh_backward_outf` |
| `at::hardtanh_out` | `RbTorchAI.hardtanh_out` |
| `at::hardtanh_outf` | `RbTorchAI.hardtanh_outf` |
| `at::heaviside_out` | `RbTorchAI.heaviside_out` |
| `at::heaviside_outf` | `RbTorchAI.heaviside_outf` |
| `at::histc_out` | `RbTorchAI.histc_out` |
| `at::histc_outf` | `RbTorchAI.histc_outf` |
| `at::histogram_out` | `RbTorchAI.histogram_out` |
| `at::histogram_outf` | `RbTorchAI.histogram_outf` |
| `at::hspmm_out` | `RbTorchAI.hspmm_out` |
| `at::hspmm_outf` | `RbTorchAI.hspmm_outf` |
| `at::hstack_out` | `RbTorchAI.hstack_out` |
| `at::hstack_outf` | `RbTorchAI.hstack_outf` |
| `at::huber_loss_backward_out` | `RbTorchAI.huber_loss_backward_out` |
| `at::huber_loss_backward_outf` | `RbTorchAI.huber_loss_backward_outf` |
| `at::huber_loss_out` | `RbTorchAI.huber_loss_out` |
| `at::huber_loss_outf` | `RbTorchAI.huber_loss_outf` |
| `at::hypot_out` | `RbTorchAI.hypot_out` |
| `at::hypot_outf` | `RbTorchAI.hypot_outf` |
| `at::i0_` | `RbTorchAI.i0_` |
| `at::i0_out` | `RbTorchAI.i0_out` |
| `at::i0_outf` | `RbTorchAI.i0_outf` |
| `at::igamma_out` | `RbTorchAI.igamma_out` |
| `at::igamma_outf` | `RbTorchAI.igamma_outf` |
| `at::igammac_out` | `RbTorchAI.igammac_out` |
| `at::igammac_outf` | `RbTorchAI.igammac_outf` |
| `at::im2col_out` | `RbTorchAI.im2col_out` |
| `at::im2col_outf` | `RbTorchAI.im2col_outf` |
| `at::index_add_out` | `RbTorchAI.index_add_out` |
| `at::index_add_outf` | `RbTorchAI.index_add_outf` |
| `at::index_copy_out` | `RbTorchAI.index_copy_out` |
| `at::index_copy_outf` | `RbTorchAI.index_copy_outf` |
| `at::index_fill_out` | `RbTorchAI.index_fill_out` |
| `at::index_fill_outf` | `RbTorchAI.index_fill_outf` |
| `at::index_out` | `RbTorchAI.index_out` |
| `at::index_outf` | `RbTorchAI.index_outf` |
| `at::index_put_` | `RbTorchAI.index_put_` |
| `at::index_put_out` | `RbTorchAI.index_put_out` |
| `at::index_put_outf` | `RbTorchAI.index_put_outf` |
| `at::index_reduce_out` | `RbTorchAI.index_reduce_out` |
| `at::index_reduce_outf` | `RbTorchAI.index_reduce_outf` |
| `at::index_select_out` | `RbTorchAI.index_select_out` |
| `at::index_select_outf` | `RbTorchAI.index_select_outf` |
| `at::indices_copy_out` | `RbTorchAI.indices_copy_out` |
| `at::indices_copy_outf` | `RbTorchAI.indices_copy_outf` |
| `at::inner_out` | `RbTorchAI.inner_out` |
| `at::inner_outf` | `RbTorchAI.inner_outf` |
| `at::int_repr_out` | `RbTorchAI.int_repr_out` |
| `at::int_repr_outf` | `RbTorchAI.int_repr_outf` |
| `at::inverse_out` | `RbTorchAI.inverse_out` |
| `at::inverse_outf` | `RbTorchAI.inverse_outf` |
| `at::isin_out` | `RbTorchAI.isin_out` |
| `at::isin_outf` | `RbTorchAI.isin_outf` |
| `at::isinf_out` | `RbTorchAI.isinf_out` |
| `at::isinf_outf` | `RbTorchAI.isinf_outf` |
| `at::isnan_out` | `RbTorchAI.isnan_out` |
| `at::isnan_outf` | `RbTorchAI.isnan_outf` |
| `at::isneginf_out` | `RbTorchAI.isneginf_out` |
| `at::isneginf_outf` | `RbTorchAI.isneginf_outf` |
| `at::isposinf_out` | `RbTorchAI.isposinf_out` |
| `at::isposinf_outf` | `RbTorchAI.isposinf_outf` |
| `at::kaiser_window_out` | `RbTorchAI.kaiser_window_out` |
| `at::kaiser_window_outf` | `RbTorchAI.kaiser_window_outf` |
| `at::kron_out` | `RbTorchAI.kron_out` |
| `at::kron_outf` | `RbTorchAI.kron_outf` |
| `at::kthvalue_out` | `RbTorchAI.kthvalue_out` |
| `at::kthvalue_outf` | `RbTorchAI.kthvalue_outf` |
| `at::kthvalue_symint_out` | `RbTorchAI.kthvalue_symint_out` |
| `at::kthvalue_symint_outf` | `RbTorchAI.kthvalue_symint_outf` |
| `at::lcm_` | `RbTorchAI.lcm_` |
| `at::lcm_out` | `RbTorchAI.lcm_out` |
| `at::lcm_outf` | `RbTorchAI.lcm_outf` |
| `at::ldexp_` | `RbTorchAI.ldexp_` |
| `at::ldexp_out` | `RbTorchAI.ldexp_out` |
| `at::ldexp_outf` | `RbTorchAI.ldexp_outf` |
| `at::le_out` | `RbTorchAI.le_out` |
| `at::le_outf` | `RbTorchAI.le_outf` |
| `at::leaky_relu_` | `RbTorchAI.leaky_relu_` |
| `at::leaky_relu_backward_out` | `RbTorchAI.leaky_relu_backward_out` |
| `at::leaky_relu_backward_outf` | `RbTorchAI.leaky_relu_backward_outf` |
| `at::leaky_relu_out` | `RbTorchAI.leaky_relu_out` |
| `at::leaky_relu_outf` | `RbTorchAI.leaky_relu_outf` |
| `at::lerp_out` | `RbTorchAI.lerp_out` |
| `at::lerp_outf` | `RbTorchAI.lerp_outf` |
| `at::less_equal_out` | `RbTorchAI.less_equal_out` |
| `at::less_equal_outf` | `RbTorchAI.less_equal_outf` |
| `at::less_out` | `RbTorchAI.less_out` |
| `at::less_outf` | `RbTorchAI.less_outf` |
| `at::lgamma_out` | `RbTorchAI.lgamma_out` |
| `at::lgamma_outf` | `RbTorchAI.lgamma_outf` |
| `at::lift_fresh_copy_out` | `RbTorchAI.lift_fresh_copy_out` |
| `at::lift_fresh_copy_outf` | `RbTorchAI.lift_fresh_copy_outf` |
| `at::lift_out` | `RbTorchAI.lift_out` |
| `at::lift_outf` | `RbTorchAI.lift_outf` |
| `at::linalg_cholesky_ex_out` | `RbTorchAI.linalg_cholesky_ex_out` |
| `at::linalg_cholesky_ex_outf` | `RbTorchAI.linalg_cholesky_ex_outf` |
| `at::linalg_cholesky_out` | `RbTorchAI.linalg_cholesky_out` |
| `at::linalg_cholesky_outf` | `RbTorchAI.linalg_cholesky_outf` |
| `at::linalg_cond_out` | `RbTorchAI.linalg_cond_out` |
| `at::linalg_cond_outf` | `RbTorchAI.linalg_cond_outf` |
| `at::linalg_cross_out` | `RbTorchAI.linalg_cross_out` |
| `at::linalg_cross_outf` | `RbTorchAI.linalg_cross_outf` |
| `at::linalg_det_out` | `RbTorchAI.linalg_det_out` |
| `at::linalg_det_outf` | `RbTorchAI.linalg_det_outf` |
| `at::linalg_eig_out` | `RbTorchAI.linalg_eig_out` |
| `at::linalg_eig_outf` | `RbTorchAI.linalg_eig_outf` |
| `at::linalg_eigh_out` | `RbTorchAI.linalg_eigh_out` |
| `at::linalg_eigh_outf` | `RbTorchAI.linalg_eigh_outf` |
| `at::linalg_eigvals_out` | `RbTorchAI.linalg_eigvals_out` |
| `at::linalg_eigvals_outf` | `RbTorchAI.linalg_eigvals_outf` |
| `at::linalg_eigvalsh_out` | `RbTorchAI.linalg_eigvalsh_out` |
| `at::linalg_eigvalsh_outf` | `RbTorchAI.linalg_eigvalsh_outf` |
| `at::linalg_householder_product_out` | `RbTorchAI.linalg_householder_product_out` |
| `at::linalg_householder_product_outf` | `RbTorchAI.linalg_householder_product_outf` |
| `at::linalg_inv_ex_out` | `RbTorchAI.linalg_inv_ex_out` |
| `at::linalg_inv_ex_outf` | `RbTorchAI.linalg_inv_ex_outf` |
| `at::linalg_inv_out` | `RbTorchAI.linalg_inv_out` |
| `at::linalg_inv_outf` | `RbTorchAI.linalg_inv_outf` |
| `at::linalg_ldl_factor_ex_out` | `RbTorchAI.linalg_ldl_factor_ex_out` |
| `at::linalg_ldl_factor_ex_outf` | `RbTorchAI.linalg_ldl_factor_ex_outf` |
| `at::linalg_ldl_factor_out` | `RbTorchAI.linalg_ldl_factor_out` |
| `at::linalg_ldl_factor_outf` | `RbTorchAI.linalg_ldl_factor_outf` |
| `at::linalg_ldl_solve_out` | `RbTorchAI.linalg_ldl_solve_out` |
| `at::linalg_ldl_solve_outf` | `RbTorchAI.linalg_ldl_solve_outf` |
| `at::linalg_lstsq_out` | `RbTorchAI.linalg_lstsq_out` |
| `at::linalg_lstsq_outf` | `RbTorchAI.linalg_lstsq_outf` |
| `at::linalg_lu_factor_ex_out` | `RbTorchAI.linalg_lu_factor_ex_out` |
| `at::linalg_lu_factor_ex_outf` | `RbTorchAI.linalg_lu_factor_ex_outf` |
| `at::linalg_lu_factor_out` | `RbTorchAI.linalg_lu_factor_out` |
| `at::linalg_lu_factor_outf` | `RbTorchAI.linalg_lu_factor_outf` |
| `at::linalg_lu_out` | `RbTorchAI.linalg_lu_out` |
| `at::linalg_lu_outf` | `RbTorchAI.linalg_lu_outf` |
| `at::linalg_lu_solve_out` | `RbTorchAI.linalg_lu_solve_out` |
| `at::linalg_lu_solve_outf` | `RbTorchAI.linalg_lu_solve_outf` |
| `at::linalg_matmul_out` | `RbTorchAI.linalg_matmul_out` |
| `at::linalg_matmul_outf` | `RbTorchAI.linalg_matmul_outf` |
| `at::linalg_matrix_exp_out` | `RbTorchAI.linalg_matrix_exp_out` |
| `at::linalg_matrix_exp_outf` | `RbTorchAI.linalg_matrix_exp_outf` |
| `at::linalg_matrix_norm_out` | `RbTorchAI.linalg_matrix_norm_out` |
| `at::linalg_matrix_norm_outf` | `RbTorchAI.linalg_matrix_norm_outf` |
| `at::linalg_matrix_power_out` | `RbTorchAI.linalg_matrix_power_out` |
| `at::linalg_matrix_power_outf` | `RbTorchAI.linalg_matrix_power_outf` |
| `at::linalg_matrix_rank_out` | `RbTorchAI.linalg_matrix_rank_out` |
| `at::linalg_matrix_rank_outf` | `RbTorchAI.linalg_matrix_rank_outf` |
| `at::linalg_multi_dot_out` | `RbTorchAI.linalg_multi_dot_out` |
| `at::linalg_multi_dot_outf` | `RbTorchAI.linalg_multi_dot_outf` |
| `at::linalg_norm_out` | `RbTorchAI.linalg_norm_out` |
| `at::linalg_norm_outf` | `RbTorchAI.linalg_norm_outf` |
| `at::linalg_pinv_out` | `RbTorchAI.linalg_pinv_out` |
| `at::linalg_pinv_outf` | `RbTorchAI.linalg_pinv_outf` |
| `at::linalg_qr_out` | `RbTorchAI.linalg_qr_out` |
| `at::linalg_qr_outf` | `RbTorchAI.linalg_qr_outf` |
| `at::linalg_slogdet_out` | `RbTorchAI.linalg_slogdet_out` |
| `at::linalg_slogdet_outf` | `RbTorchAI.linalg_slogdet_outf` |
| `at::linalg_solve_ex_out` | `RbTorchAI.linalg_solve_ex_out` |
| `at::linalg_solve_ex_outf` | `RbTorchAI.linalg_solve_ex_outf` |
| `at::linalg_solve_out` | `RbTorchAI.linalg_solve_out` |
| `at::linalg_solve_outf` | `RbTorchAI.linalg_solve_outf` |
| `at::linalg_solve_triangular_out` | `RbTorchAI.linalg_solve_triangular_out` |
| `at::linalg_solve_triangular_outf` | `RbTorchAI.linalg_solve_triangular_outf` |
| `at::linalg_svd_out` | `RbTorchAI.linalg_svd_out` |
| `at::linalg_svd_outf` | `RbTorchAI.linalg_svd_outf` |
| `at::linalg_svdvals_out` | `RbTorchAI.linalg_svdvals_out` |
| `at::linalg_svdvals_outf` | `RbTorchAI.linalg_svdvals_outf` |
| `at::linalg_tensorinv_out` | `RbTorchAI.linalg_tensorinv_out` |
| `at::linalg_tensorinv_outf` | `RbTorchAI.linalg_tensorinv_outf` |
| `at::linalg_tensorsolve_out` | `RbTorchAI.linalg_tensorsolve_out` |
| `at::linalg_tensorsolve_outf` | `RbTorchAI.linalg_tensorsolve_outf` |
| `at::linalg_vecdot_out` | `RbTorchAI.linalg_vecdot_out` |
| `at::linalg_vecdot_outf` | `RbTorchAI.linalg_vecdot_outf` |
| `at::linalg_vector_norm_out` | `RbTorchAI.linalg_vector_norm_out` |
| `at::linalg_vector_norm_outf` | `RbTorchAI.linalg_vector_norm_outf` |
| `at::linear_backward_out` | `RbTorchAI.linear_backward_out` |
| `at::linear_backward_outf` | `RbTorchAI.linear_backward_outf` |
| `at::linear_out` | `RbTorchAI.linear_out` |
| `at::linear_outf` | `RbTorchAI.linear_outf` |
| `at::linspace_out` | `RbTorchAI.linspace_out` |
| `at::linspace_outf` | `RbTorchAI.linspace_outf` |
| `at::log10_` | `RbTorchAI.log10_` |
| `at::log10_out` | `RbTorchAI.log10_out` |
| `at::log10_outf` | `RbTorchAI.log10_outf` |
| `at::log1p_` | `RbTorchAI.log1p_` |
| `at::log1p_out` | `RbTorchAI.log1p_out` |
| `at::log1p_outf` | `RbTorchAI.log1p_outf` |
| `at::log2_` | `RbTorchAI.log2_` |
| `at::log2_out` | `RbTorchAI.log2_out` |
| `at::log2_outf` | `RbTorchAI.log2_outf` |
| `at::log_` | `RbTorchAI.log_` |
| `at::log_normal_out` | `RbTorchAI.log_normal_out` |
| `at::log_normal_outf` | `RbTorchAI.log_normal_outf` |
| `at::log_out` | `RbTorchAI.log_out` |
| `at::log_outf` | `RbTorchAI.log_outf` |
| `at::log_sigmoid_backward_out` | `RbTorchAI.log_sigmoid_backward_out` |
| `at::log_sigmoid_backward_outf` | `RbTorchAI.log_sigmoid_backward_outf` |
| `at::log_sigmoid_forward_out` | `RbTorchAI.log_sigmoid_forward_out` |
| `at::log_sigmoid_forward_outf` | `RbTorchAI.log_sigmoid_forward_outf` |
| `at::log_sigmoid_out` | `RbTorchAI.log_sigmoid_out` |
| `at::log_sigmoid_outf` | `RbTorchAI.log_sigmoid_outf` |
| `at::log_softmax_out` | `RbTorchAI.log_softmax_out` |
| `at::log_softmax_outf` | `RbTorchAI.log_softmax_outf` |
| `at::logaddexp2_out` | `RbTorchAI.logaddexp2_out` |
| `at::logaddexp2_outf` | `RbTorchAI.logaddexp2_outf` |
| `at::logaddexp_out` | `RbTorchAI.logaddexp_out` |
| `at::logaddexp_outf` | `RbTorchAI.logaddexp_outf` |
| `at::logcumsumexp_out` | `RbTorchAI.logcumsumexp_out` |
| `at::logcumsumexp_outf` | `RbTorchAI.logcumsumexp_outf` |
| `at::logical_and_out` | `RbTorchAI.logical_and_out` |
| `at::logical_and_outf` | `RbTorchAI.logical_and_outf` |
| `at::logical_not_out` | `RbTorchAI.logical_not_out` |
| `at::logical_not_outf` | `RbTorchAI.logical_not_outf` |
| `at::logical_or_out` | `RbTorchAI.logical_or_out` |
| `at::logical_or_outf` | `RbTorchAI.logical_or_outf` |
| `at::logical_xor_out` | `RbTorchAI.logical_xor_out` |
| `at::logical_xor_outf` | `RbTorchAI.logical_xor_outf` |
| `at::logit_` | `RbTorchAI.logit_` |
| `at::logit_backward_out` | `RbTorchAI.logit_backward_out` |
| `at::logit_backward_outf` | `RbTorchAI.logit_backward_outf` |
| `at::logit_out` | `RbTorchAI.logit_out` |
| `at::logit_outf` | `RbTorchAI.logit_outf` |
| `at::logspace_out` | `RbTorchAI.logspace_out` |
| `at::logspace_outf` | `RbTorchAI.logspace_outf` |
| `at::logsumexp_out` | `RbTorchAI.logsumexp_out` |
| `at::logsumexp_outf` | `RbTorchAI.logsumexp_outf` |
| `at::lstm_mps_backward_out` | `RbTorchAI.lstm_mps_backward_out` |
| `at::lstm_mps_backward_outf` | `RbTorchAI.lstm_mps_backward_outf` |
| `at::lt_out` | `RbTorchAI.lt_out` |
| `at::lt_outf` | `RbTorchAI.lt_outf` |
| `at::lu_solve_out` | `RbTorchAI.lu_solve_out` |
| `at::lu_solve_outf` | `RbTorchAI.lu_solve_outf` |
| `at::lu_unpack_out` | `RbTorchAI.lu_unpack_out` |
| `at::lu_unpack_outf` | `RbTorchAI.lu_unpack_outf` |
| `at::masked_fill_out` | `RbTorchAI.masked_fill_out` |
| `at::masked_fill_outf` | `RbTorchAI.masked_fill_outf` |
| `at::masked_scatter_out` | `RbTorchAI.masked_scatter_out` |
| `at::masked_scatter_outf` | `RbTorchAI.masked_scatter_outf` |
| `at::masked_select_out` | `RbTorchAI.masked_select_out` |
| `at::masked_select_outf` | `RbTorchAI.masked_select_outf` |
| `at::matmul_backward_out` | `RbTorchAI.matmul_backward_out` |
| `at::matmul_backward_outf` | `RbTorchAI.matmul_backward_outf` |
| `at::matmul_out` | `RbTorchAI.matmul_out` |
| `at::matmul_outf` | `RbTorchAI.matmul_outf` |
| `at::matrix_power_out` | `RbTorchAI.matrix_power_out` |
| `at::matrix_power_outf` | `RbTorchAI.matrix_power_outf` |
| `at::max_out` | `RbTorchAI.max_out` |
| `at::max_outf` | `RbTorchAI.max_outf` |
| `at::max_pool2d_backward_out` | `RbTorchAI.max_pool2d_backward_out` |
| `at::max_pool2d_backward_outf` | `RbTorchAI.max_pool2d_backward_outf` |
| `at::max_pool2d_with_indices_backward_out` | `RbTorchAI.max_pool2d_with_indices_backward_out` |
| `at::max_pool2d_with_indices_backward_outf` | `RbTorchAI.max_pool2d_with_indices_backward_outf` |
| `at::max_pool2d_with_indices_out` | `RbTorchAI.max_pool2d_with_indices_out` |
| `at::max_pool2d_with_indices_outf` | `RbTorchAI.max_pool2d_with_indices_outf` |
| `at::max_pool3d_with_indices_backward_out` | `RbTorchAI.max_pool3d_with_indices_backward_out` |
| `at::max_pool3d_with_indices_backward_outf` | `RbTorchAI.max_pool3d_with_indices_backward_outf` |
| `at::max_pool3d_with_indices_out` | `RbTorchAI.max_pool3d_with_indices_out` |
| `at::max_pool3d_with_indices_outf` | `RbTorchAI.max_pool3d_with_indices_outf` |
| `at::max_unpool2d_out` | `RbTorchAI.max_unpool2d_out` |
| `at::max_unpool2d_outf` | `RbTorchAI.max_unpool2d_outf` |
| `at::max_unpool2d_symint_out` | `RbTorchAI.max_unpool2d_symint_out` |
| `at::max_unpool2d_symint_outf` | `RbTorchAI.max_unpool2d_symint_outf` |
| `at::max_unpool3d_out` | `RbTorchAI.max_unpool3d_out` |
| `at::max_unpool3d_outf` | `RbTorchAI.max_unpool3d_outf` |
| `at::max_unpool3d_symint_out` | `RbTorchAI.max_unpool3d_symint_out` |
| `at::max_unpool3d_symint_outf` | `RbTorchAI.max_unpool3d_symint_outf` |
| `at::maximum_out` | `RbTorchAI.maximum_out` |
| `at::maximum_outf` | `RbTorchAI.maximum_outf` |
| `at::mean_out` | `RbTorchAI.mean_out` |
| `at::mean_outf` | `RbTorchAI.mean_outf` |
| `at::median_out` | `RbTorchAI.median_out` |
| `at::median_outf` | `RbTorchAI.median_outf` |
| `at::min_out` | `RbTorchAI.min_out` |
| `at::min_outf` | `RbTorchAI.min_outf` |
| `at::minimum_out` | `RbTorchAI.minimum_out` |
| `at::minimum_outf` | `RbTorchAI.minimum_outf` |
| `at::miopen_batch_norm_backward_out` | `RbTorchAI.miopen_batch_norm_backward_out` |
| `at::miopen_batch_norm_backward_outf` | `RbTorchAI.miopen_batch_norm_backward_outf` |
| `at::miopen_batch_norm_out` | `RbTorchAI.miopen_batch_norm_out` |
| `at::miopen_batch_norm_outf` | `RbTorchAI.miopen_batch_norm_outf` |
| `at::miopen_convolution_out` | `RbTorchAI.miopen_convolution_out` |
| `at::miopen_convolution_outf` | `RbTorchAI.miopen_convolution_outf` |
| `at::miopen_convolution_symint_out` | `RbTorchAI.miopen_convolution_symint_out` |
| `at::miopen_convolution_symint_outf` | `RbTorchAI.miopen_convolution_symint_outf` |
| `at::miopen_convolution_transpose_out` | `RbTorchAI.miopen_convolution_transpose_out` |
| `at::miopen_convolution_transpose_outf` | `RbTorchAI.miopen_convolution_transpose_outf` |
| `at::miopen_convolution_transpose_symint_out` | `RbTorchAI.miopen_convolution_transpose_symint_out` |
| `at::miopen_convolution_transpose_symint_outf` | `RbTorchAI.miopen_convolution_transpose_symint_outf` |
| `at::miopen_depthwise_convolution_out` | `RbTorchAI.miopen_depthwise_convolution_out` |
| `at::miopen_depthwise_convolution_outf` | `RbTorchAI.miopen_depthwise_convolution_outf` |
| `at::miopen_depthwise_convolution_symint_out` | `RbTorchAI.miopen_depthwise_convolution_symint_out` |
| `at::miopen_depthwise_convolution_symint_outf` | `RbTorchAI.miopen_depthwise_convolution_symint_outf` |
| `at::miopen_rnn_backward_out` | `RbTorchAI.miopen_rnn_backward_out` |
| `at::miopen_rnn_backward_outf` | `RbTorchAI.miopen_rnn_backward_outf` |
| `at::miopen_rnn_out` | `RbTorchAI.miopen_rnn_out` |
| `at::miopen_rnn_outf` | `RbTorchAI.miopen_rnn_outf` |
| `at::mish_` | `RbTorchAI.mish_` |
| `at::mish_out` | `RbTorchAI.mish_out` |
| `at::mish_outf` | `RbTorchAI.mish_outf` |
| `at::mkldnn_adaptive_avg_pool2d_backward_out` | `RbTorchAI.mkldnn_adaptive_avg_pool2d_backward_out` |
| `at::mkldnn_adaptive_avg_pool2d_backward_outf` | `RbTorchAI.mkldnn_adaptive_avg_pool2d_backward_outf` |
| `at::mkldnn_adaptive_avg_pool2d_out` | `RbTorchAI.mkldnn_adaptive_avg_pool2d_out` |
| `at::mkldnn_adaptive_avg_pool2d_outf` | `RbTorchAI.mkldnn_adaptive_avg_pool2d_outf` |
| `at::mkldnn_convolution_out` | `RbTorchAI.mkldnn_convolution_out` |
| `at::mkldnn_convolution_outf` | `RbTorchAI.mkldnn_convolution_outf` |
| `at::mkldnn_convolution_symint_out` | `RbTorchAI.mkldnn_convolution_symint_out` |
| `at::mkldnn_convolution_symint_outf` | `RbTorchAI.mkldnn_convolution_symint_outf` |
| `at::mkldnn_linear_backward_input_out` | `RbTorchAI.mkldnn_linear_backward_input_out` |
| `at::mkldnn_linear_backward_input_outf` | `RbTorchAI.mkldnn_linear_backward_input_outf` |
| `at::mkldnn_linear_backward_out` | `RbTorchAI.mkldnn_linear_backward_out` |
| `at::mkldnn_linear_backward_outf` | `RbTorchAI.mkldnn_linear_backward_outf` |
| `at::mkldnn_linear_backward_weights_out` | `RbTorchAI.mkldnn_linear_backward_weights_out` |
| `at::mkldnn_linear_backward_weights_outf` | `RbTorchAI.mkldnn_linear_backward_weights_outf` |
| `at::mkldnn_linear_out` | `RbTorchAI.mkldnn_linear_out` |
| `at::mkldnn_linear_outf` | `RbTorchAI.mkldnn_linear_outf` |
| `at::mkldnn_max_pool2d_backward_out` | `RbTorchAI.mkldnn_max_pool2d_backward_out` |
| `at::mkldnn_max_pool2d_backward_outf` | `RbTorchAI.mkldnn_max_pool2d_backward_outf` |
| `at::mkldnn_max_pool2d_out` | `RbTorchAI.mkldnn_max_pool2d_out` |
| `at::mkldnn_max_pool2d_outf` | `RbTorchAI.mkldnn_max_pool2d_outf` |
| `at::mkldnn_max_pool3d_backward_out` | `RbTorchAI.mkldnn_max_pool3d_backward_out` |
| `at::mkldnn_max_pool3d_backward_outf` | `RbTorchAI.mkldnn_max_pool3d_backward_outf` |
| `at::mkldnn_max_pool3d_out` | `RbTorchAI.mkldnn_max_pool3d_out` |
| `at::mkldnn_max_pool3d_outf` | `RbTorchAI.mkldnn_max_pool3d_outf` |
| `at::mkldnn_reorder_conv2d_weight_out` | `RbTorchAI.mkldnn_reorder_conv2d_weight_out` |
| `at::mkldnn_reorder_conv2d_weight_outf` | `RbTorchAI.mkldnn_reorder_conv2d_weight_outf` |
| `at::mkldnn_reorder_conv2d_weight_symint_out` | `RbTorchAI.mkldnn_reorder_conv2d_weight_symint_out` |
| `at::mkldnn_reorder_conv2d_weight_symint_outf` | `RbTorchAI.mkldnn_reorder_conv2d_weight_symint_outf` |
| `at::mkldnn_reorder_conv3d_weight_out` | `RbTorchAI.mkldnn_reorder_conv3d_weight_out` |
| `at::mkldnn_reorder_conv3d_weight_outf` | `RbTorchAI.mkldnn_reorder_conv3d_weight_outf` |
| `at::mkldnn_reorder_conv3d_weight_symint_out` | `RbTorchAI.mkldnn_reorder_conv3d_weight_symint_out` |
| `at::mkldnn_reorder_conv3d_weight_symint_outf` | `RbTorchAI.mkldnn_reorder_conv3d_weight_symint_outf` |
| `at::mkldnn_rnn_layer_backward_out` | `RbTorchAI.mkldnn_rnn_layer_backward_out` |
| `at::mkldnn_rnn_layer_backward_outf` | `RbTorchAI.mkldnn_rnn_layer_backward_outf` |
| `at::mkldnn_rnn_layer_out` | `RbTorchAI.mkldnn_rnn_layer_out` |
| `at::mkldnn_rnn_layer_outf` | `RbTorchAI.mkldnn_rnn_layer_outf` |
| `at::mm_out` | `RbTorchAI.mm_out` |
| `at::mm_outf` | `RbTorchAI.mm_outf` |
| `at::mode_out` | `RbTorchAI.mode_out` |
| `at::mode_outf` | `RbTorchAI.mode_outf` |
| `at::mps_convolution_backward_out` | `RbTorchAI.mps_convolution_backward_out` |
| `at::mps_convolution_backward_outf` | `RbTorchAI.mps_convolution_backward_outf` |
| `at::mps_convolution_backward_symint_out` | `RbTorchAI.mps_convolution_backward_symint_out` |
| `at::mps_convolution_backward_symint_outf` | `RbTorchAI.mps_convolution_backward_symint_outf` |
| `at::mps_convolution_transpose_backward_out` | `RbTorchAI.mps_convolution_transpose_backward_out` |
| `at::mps_convolution_transpose_backward_outf` | `RbTorchAI.mps_convolution_transpose_backward_outf` |
| `at::mps_convolution_transpose_backward_symint_out` | `RbTorchAI.mps_convolution_transpose_backward_symint_out` |
| `at::mps_convolution_transpose_backward_symint_outf` | `RbTorchAI.mps_convolution_transpose_backward_symint_outf` |
| `at::mse_loss_backward_out` | `RbTorchAI.mse_loss_backward_out` |
| `at::mse_loss_backward_outf` | `RbTorchAI.mse_loss_backward_outf` |
| `at::mse_loss_out` | `RbTorchAI.mse_loss_out` |
| `at::mse_loss_outf` | `RbTorchAI.mse_loss_outf` |
| `at::msort_out` | `RbTorchAI.msort_out` |
| `at::msort_outf` | `RbTorchAI.msort_outf` |
| `at::mul_out` | `RbTorchAI.mul_out` |
| `at::mul_outf` | `RbTorchAI.mul_outf` |
| `at::multi_margin_loss_backward_out` | `RbTorchAI.multi_margin_loss_backward_out` |
| `at::multi_margin_loss_backward_outf` | `RbTorchAI.multi_margin_loss_backward_outf` |
| `at::multi_margin_loss_out` | `RbTorchAI.multi_margin_loss_out` |
| `at::multi_margin_loss_outf` | `RbTorchAI.multi_margin_loss_outf` |
| `at::multilabel_margin_loss_backward_out` | `RbTorchAI.multilabel_margin_loss_backward_out` |
| `at::multilabel_margin_loss_backward_outf` | `RbTorchAI.multilabel_margin_loss_backward_outf` |
| `at::multilabel_margin_loss_forward_out` | `RbTorchAI.multilabel_margin_loss_forward_out` |
| `at::multilabel_margin_loss_forward_outf` | `RbTorchAI.multilabel_margin_loss_forward_outf` |
| `at::multilabel_margin_loss_out` | `RbTorchAI.multilabel_margin_loss_out` |
| `at::multilabel_margin_loss_outf` | `RbTorchAI.multilabel_margin_loss_outf` |
| `at::multinomial_out` | `RbTorchAI.multinomial_out` |
| `at::multinomial_outf` | `RbTorchAI.multinomial_outf` |
| `at::multinomial_symint_out` | `RbTorchAI.multinomial_symint_out` |
| `at::multinomial_symint_outf` | `RbTorchAI.multinomial_symint_outf` |
| `at::multiply_out` | `RbTorchAI.multiply_out` |
| `at::multiply_outf` | `RbTorchAI.multiply_outf` |
| `at::mv_out` | `RbTorchAI.mv_out` |
| `at::mv_outf` | `RbTorchAI.mv_outf` |
| `at::mvlgamma_out` | `RbTorchAI.mvlgamma_out` |
| `at::mvlgamma_outf` | `RbTorchAI.mvlgamma_outf` |
| `at::nan_to_num_` | `RbTorchAI.nan_to_num_` |
| `at::nan_to_num_out` | `RbTorchAI.nan_to_num_out` |
| `at::nan_to_num_outf` | `RbTorchAI.nan_to_num_outf` |
| `at::nanmean_out` | `RbTorchAI.nanmean_out` |
| `at::nanmean_outf` | `RbTorchAI.nanmean_outf` |
| `at::nanmedian_out` | `RbTorchAI.nanmedian_out` |
| `at::nanmedian_outf` | `RbTorchAI.nanmedian_outf` |
| `at::nanquantile_out` | `RbTorchAI.nanquantile_out` |
| `at::nanquantile_outf` | `RbTorchAI.nanquantile_outf` |
| `at::nansum_out` | `RbTorchAI.nansum_out` |
| `at::nansum_outf` | `RbTorchAI.nansum_outf` |
| `at::narrow_copy_out` | `RbTorchAI.narrow_copy_out` |
| `at::narrow_copy_outf` | `RbTorchAI.narrow_copy_outf` |
| `at::narrow_copy_symint_out` | `RbTorchAI.narrow_copy_symint_out` |
| `at::narrow_copy_symint_outf` | `RbTorchAI.narrow_copy_symint_outf` |
| `at::native_batch_norm_backward_out` | `RbTorchAI.native_batch_norm_backward_out` |
| `at::native_batch_norm_backward_outf` | `RbTorchAI.native_batch_norm_backward_outf` |
| `at::native_batch_norm_out` | `RbTorchAI.native_batch_norm_out` |
| `at::native_batch_norm_outf` | `RbTorchAI.native_batch_norm_outf` |
| `at::native_dropout_backward_out` | `RbTorchAI.native_dropout_backward_out` |
| `at::native_dropout_backward_outf` | `RbTorchAI.native_dropout_backward_outf` |
| `at::native_dropout_out` | `RbTorchAI.native_dropout_out` |
| `at::native_dropout_outf` | `RbTorchAI.native_dropout_outf` |
| `at::native_group_norm_backward_out` | `RbTorchAI.native_group_norm_backward_out` |
| `at::native_group_norm_backward_outf` | `RbTorchAI.native_group_norm_backward_outf` |
| `at::native_group_norm_backward_symint_out` | `RbTorchAI.native_group_norm_backward_symint_out` |
| `at::native_group_norm_backward_symint_outf` | `RbTorchAI.native_group_norm_backward_symint_outf` |
| `at::native_group_norm_out` | `RbTorchAI.native_group_norm_out` |
| `at::native_group_norm_outf` | `RbTorchAI.native_group_norm_outf` |
| `at::native_group_norm_symint_out` | `RbTorchAI.native_group_norm_symint_out` |
| `at::native_group_norm_symint_outf` | `RbTorchAI.native_group_norm_symint_outf` |
| `at::native_layer_norm_backward_out` | `RbTorchAI.native_layer_norm_backward_out` |
| `at::native_layer_norm_backward_outf` | `RbTorchAI.native_layer_norm_backward_outf` |
| `at::native_layer_norm_backward_symint_out` | `RbTorchAI.native_layer_norm_backward_symint_out` |
| `at::native_layer_norm_backward_symint_outf` | `RbTorchAI.native_layer_norm_backward_symint_outf` |
| `at::native_layer_norm_out` | `RbTorchAI.native_layer_norm_out` |
| `at::native_layer_norm_outf` | `RbTorchAI.native_layer_norm_outf` |
| `at::native_layer_norm_symint_out` | `RbTorchAI.native_layer_norm_symint_out` |
| `at::native_layer_norm_symint_outf` | `RbTorchAI.native_layer_norm_symint_outf` |
| `at::native_norm_out` | `RbTorchAI.native_norm_out` |
| `at::native_norm_outf` | `RbTorchAI.native_norm_outf` |
| `at::ne_out` | `RbTorchAI.ne_out` |
| `at::ne_outf` | `RbTorchAI.ne_outf` |
| `at::neg_` | `RbTorchAI.neg_` |
| `at::neg_out` | `RbTorchAI.neg_out` |
| `at::neg_outf` | `RbTorchAI.neg_outf` |
| `at::negative_` | `RbTorchAI.negative_` |
| `at::negative_out` | `RbTorchAI.negative_out` |
| `at::negative_outf` | `RbTorchAI.negative_outf` |
| `at::new_empty_out` | `RbTorchAI.new_empty_out` |
| `at::new_empty_outf` | `RbTorchAI.new_empty_outf` |
| `at::new_empty_strided_out` | `RbTorchAI.new_empty_strided_out` |
| `at::new_empty_strided_outf` | `RbTorchAI.new_empty_strided_outf` |
| `at::new_empty_strided_symint_out` | `RbTorchAI.new_empty_strided_symint_out` |
| `at::new_empty_strided_symint_outf` | `RbTorchAI.new_empty_strided_symint_outf` |
| `at::new_empty_symint_out` | `RbTorchAI.new_empty_symint_out` |
| `at::new_empty_symint_outf` | `RbTorchAI.new_empty_symint_outf` |
| `at::new_full_out` | `RbTorchAI.new_full_out` |
| `at::new_full_outf` | `RbTorchAI.new_full_outf` |
| `at::new_full_symint_out` | `RbTorchAI.new_full_symint_out` |
| `at::new_full_symint_outf` | `RbTorchAI.new_full_symint_outf` |
| `at::new_ones_out` | `RbTorchAI.new_ones_out` |
| `at::new_ones_outf` | `RbTorchAI.new_ones_outf` |
| `at::new_ones_symint_out` | `RbTorchAI.new_ones_symint_out` |
| `at::new_ones_symint_outf` | `RbTorchAI.new_ones_symint_outf` |
| `at::new_zeros_out` | `RbTorchAI.new_zeros_out` |
| `at::new_zeros_outf` | `RbTorchAI.new_zeros_outf` |
| `at::new_zeros_symint_out` | `RbTorchAI.new_zeros_symint_out` |
| `at::new_zeros_symint_outf` | `RbTorchAI.new_zeros_symint_outf` |
| `at::nextafter_out` | `RbTorchAI.nextafter_out` |
| `at::nextafter_outf` | `RbTorchAI.nextafter_outf` |
| `at::nll_loss2d_backward_out` | `RbTorchAI.nll_loss2d_backward_out` |
| `at::nll_loss2d_backward_outf` | `RbTorchAI.nll_loss2d_backward_outf` |
| `at::nll_loss2d_backward_symint_out` | `RbTorchAI.nll_loss2d_backward_symint_out` |
| `at::nll_loss2d_backward_symint_outf` | `RbTorchAI.nll_loss2d_backward_symint_outf` |
| `at::nll_loss2d_forward_out` | `RbTorchAI.nll_loss2d_forward_out` |
| `at::nll_loss2d_forward_outf` | `RbTorchAI.nll_loss2d_forward_outf` |
| `at::nll_loss2d_forward_symint_out` | `RbTorchAI.nll_loss2d_forward_symint_out` |
| `at::nll_loss2d_forward_symint_outf` | `RbTorchAI.nll_loss2d_forward_symint_outf` |
| `at::nll_loss2d_out` | `RbTorchAI.nll_loss2d_out` |
| `at::nll_loss2d_outf` | `RbTorchAI.nll_loss2d_outf` |
| `at::nll_loss2d_symint_out` | `RbTorchAI.nll_loss2d_symint_out` |
| `at::nll_loss2d_symint_outf` | `RbTorchAI.nll_loss2d_symint_outf` |
| `at::nll_loss_backward_out` | `RbTorchAI.nll_loss_backward_out` |
| `at::nll_loss_backward_outf` | `RbTorchAI.nll_loss_backward_outf` |
| `at::nll_loss_backward_symint_out` | `RbTorchAI.nll_loss_backward_symint_out` |
| `at::nll_loss_backward_symint_outf` | `RbTorchAI.nll_loss_backward_symint_outf` |
| `at::nll_loss_forward_out` | `RbTorchAI.nll_loss_forward_out` |
| `at::nll_loss_forward_outf` | `RbTorchAI.nll_loss_forward_outf` |
| `at::nll_loss_forward_symint_out` | `RbTorchAI.nll_loss_forward_symint_out` |
| `at::nll_loss_forward_symint_outf` | `RbTorchAI.nll_loss_forward_symint_outf` |
| `at::nll_loss_out` | `RbTorchAI.nll_loss_out` |
| `at::nll_loss_outf` | `RbTorchAI.nll_loss_outf` |
| `at::nll_loss_symint_out` | `RbTorchAI.nll_loss_symint_out` |
| `at::nll_loss_symint_outf` | `RbTorchAI.nll_loss_symint_outf` |
| `at::nonzero_out` | `RbTorchAI.nonzero_out` |
| `at::nonzero_outf` | `RbTorchAI.nonzero_outf` |
| `at::nonzero_static_out` | `RbTorchAI.nonzero_static_out` |
| `at::nonzero_static_outf` | `RbTorchAI.nonzero_static_outf` |
| `at::nonzero_static_symint_out` | `RbTorchAI.nonzero_static_symint_out` |
| `at::nonzero_static_symint_outf` | `RbTorchAI.nonzero_static_symint_outf` |
| `at::norm_out` | `RbTorchAI.norm_out` |
| `at::norm_outf` | `RbTorchAI.norm_outf` |
| `at::normal_out` | `RbTorchAI.normal_out` |
| `at::normal_outf` | `RbTorchAI.normal_outf` |
| `at::normal_symint_out` | `RbTorchAI.normal_symint_out` |
| `at::normal_symint_outf` | `RbTorchAI.normal_symint_outf` |
| `at::not_equal_out` | `RbTorchAI.not_equal_out` |
| `at::not_equal_outf` | `RbTorchAI.not_equal_outf` |
| `at::nuclear_norm_out` | `RbTorchAI.nuclear_norm_out` |
| `at::nuclear_norm_outf` | `RbTorchAI.nuclear_norm_outf` |
| `at::ones_like_out` | `RbTorchAI.ones_like_out` |
| `at::ones_like_outf` | `RbTorchAI.ones_like_outf` |
| `at::ones_out` | `RbTorchAI.ones_out` |
| `at::ones_outf` | `RbTorchAI.ones_outf` |
| `at::ones_symint_out` | `RbTorchAI.ones_symint_out` |
| `at::ones_symint_outf` | `RbTorchAI.ones_symint_outf` |
| `at::orgqr_out` | `RbTorchAI.orgqr_out` |
| `at::orgqr_outf` | `RbTorchAI.orgqr_outf` |
| `at::ormqr_out` | `RbTorchAI.ormqr_out` |
| `at::ormqr_outf` | `RbTorchAI.ormqr_outf` |
| `at::outer_out` | `RbTorchAI.outer_out` |
| `at::outer_outf` | `RbTorchAI.outer_outf` |
| `at::permute_copy_out` | `RbTorchAI.permute_copy_out` |
| `at::permute_copy_outf` | `RbTorchAI.permute_copy_outf` |
| `at::pixel_shuffle_out` | `RbTorchAI.pixel_shuffle_out` |
| `at::pixel_shuffle_outf` | `RbTorchAI.pixel_shuffle_outf` |
| `at::pixel_unshuffle_out` | `RbTorchAI.pixel_unshuffle_out` |
| `at::pixel_unshuffle_outf` | `RbTorchAI.pixel_unshuffle_outf` |
| `at::poisson_out` | `RbTorchAI.poisson_out` |
| `at::poisson_outf` | `RbTorchAI.poisson_outf` |
| `at::polar_out` | `RbTorchAI.polar_out` |
| `at::polar_outf` | `RbTorchAI.polar_outf` |
| `at::polygamma_out` | `RbTorchAI.polygamma_out` |
| `at::polygamma_outf` | `RbTorchAI.polygamma_outf` |
| `at::pow_out` | `RbTorchAI.pow_out` |
| `at::pow_outf` | `RbTorchAI.pow_outf` |
| `at::prod_out` | `RbTorchAI.prod_out` |
| `at::prod_outf` | `RbTorchAI.prod_outf` |
| `at::put_out` | `RbTorchAI.put_out` |
| `at::put_outf` | `RbTorchAI.put_outf` |
| `at::q_per_channel_scales_out` | `RbTorchAI.q_per_channel_scales_out` |
| `at::q_per_channel_scales_outf` | `RbTorchAI.q_per_channel_scales_outf` |
| `at::q_per_channel_zero_points_out` | `RbTorchAI.q_per_channel_zero_points_out` |
| `at::q_per_channel_zero_points_outf` | `RbTorchAI.q_per_channel_zero_points_outf` |
| `at::qr_out` | `RbTorchAI.qr_out` |
| `at::qr_outf` | `RbTorchAI.qr_outf` |
| `at::quantile_out` | `RbTorchAI.quantile_out` |
| `at::quantile_outf` | `RbTorchAI.quantile_outf` |
| `at::quantize_per_channel_out` | `RbTorchAI.quantize_per_channel_out` |
| `at::quantize_per_channel_outf` | `RbTorchAI.quantize_per_channel_outf` |
| `at::quantize_per_tensor_dynamic_out` | `RbTorchAI.quantize_per_tensor_dynamic_out` |
| `at::quantize_per_tensor_dynamic_outf` | `RbTorchAI.quantize_per_tensor_dynamic_outf` |
| `at::quantize_per_tensor_out` | `RbTorchAI.quantize_per_tensor_out` |
| `at::quantize_per_tensor_outf` | `RbTorchAI.quantize_per_tensor_outf` |
| `at::quantized_batch_norm_out` | `RbTorchAI.quantized_batch_norm_out` |
| `at::quantized_batch_norm_outf` | `RbTorchAI.quantized_batch_norm_outf` |
| `at::quantized_max_pool1d_out` | `RbTorchAI.quantized_max_pool1d_out` |
| `at::quantized_max_pool1d_outf` | `RbTorchAI.quantized_max_pool1d_outf` |
| `at::quantized_max_pool2d_out` | `RbTorchAI.quantized_max_pool2d_out` |
| `at::quantized_max_pool2d_outf` | `RbTorchAI.quantized_max_pool2d_outf` |
| `at::quantized_max_pool3d_out` | `RbTorchAI.quantized_max_pool3d_out` |
| `at::quantized_max_pool3d_outf` | `RbTorchAI.quantized_max_pool3d_outf` |
| `at::rad2deg_` | `RbTorchAI.rad2deg_` |
| `at::rad2deg_out` | `RbTorchAI.rad2deg_out` |
| `at::rad2deg_outf` | `RbTorchAI.rad2deg_outf` |
| `at::rand_like_out` | `RbTorchAI.rand_like_out` |
| `at::rand_like_outf` | `RbTorchAI.rand_like_outf` |
| `at::rand_out` | `RbTorchAI.rand_out` |
| `at::rand_outf` | `RbTorchAI.rand_outf` |
| `at::rand_symint_out` | `RbTorchAI.rand_symint_out` |
| `at::rand_symint_outf` | `RbTorchAI.rand_symint_outf` |
| `at::randint_like_out` | `RbTorchAI.randint_like_out` |
| `at::randint_like_outf` | `RbTorchAI.randint_like_outf` |
| `at::randint_like_symint_out` | `RbTorchAI.randint_like_symint_out` |
| `at::randint_like_symint_outf` | `RbTorchAI.randint_like_symint_outf` |
| `at::randint_out` | `RbTorchAI.randint_out` |
| `at::randint_outf` | `RbTorchAI.randint_outf` |
| `at::randint_symint_out` | `RbTorchAI.randint_symint_out` |
| `at::randint_symint_outf` | `RbTorchAI.randint_symint_outf` |
| `at::randn_like_out` | `RbTorchAI.randn_like_out` |
| `at::randn_like_outf` | `RbTorchAI.randn_like_outf` |
| `at::randn_out` | `RbTorchAI.randn_out` |
| `at::randn_outf` | `RbTorchAI.randn_outf` |
| `at::randn_symint_out` | `RbTorchAI.randn_symint_out` |
| `at::randn_symint_outf` | `RbTorchAI.randn_symint_outf` |
| `at::random_out` | `RbTorchAI.random_out` |
| `at::random_outf` | `RbTorchAI.random_outf` |
| `at::randperm_out` | `RbTorchAI.randperm_out` |
| `at::randperm_outf` | `RbTorchAI.randperm_outf` |
| `at::randperm_symint_out` | `RbTorchAI.randperm_symint_out` |
| `at::randperm_symint_outf` | `RbTorchAI.randperm_symint_outf` |
| `at::range_out` | `RbTorchAI.range_out` |
| `at::range_outf` | `RbTorchAI.range_outf` |
| `at::reciprocal_` | `RbTorchAI.reciprocal_` |
| `at::reciprocal_out` | `RbTorchAI.reciprocal_out` |
| `at::reciprocal_outf` | `RbTorchAI.reciprocal_outf` |
| `at::reflection_pad1d_backward_out` | `RbTorchAI.reflection_pad1d_backward_out` |
| `at::reflection_pad1d_backward_outf` | `RbTorchAI.reflection_pad1d_backward_outf` |
| `at::reflection_pad1d_backward_symint_out` | `RbTorchAI.reflection_pad1d_backward_symint_out` |
| `at::reflection_pad1d_backward_symint_outf` | `RbTorchAI.reflection_pad1d_backward_symint_outf` |
| `at::reflection_pad1d_out` | `RbTorchAI.reflection_pad1d_out` |
| `at::reflection_pad1d_outf` | `RbTorchAI.reflection_pad1d_outf` |
| `at::reflection_pad1d_symint_out` | `RbTorchAI.reflection_pad1d_symint_out` |
| `at::reflection_pad1d_symint_outf` | `RbTorchAI.reflection_pad1d_symint_outf` |
| `at::reflection_pad2d_backward_out` | `RbTorchAI.reflection_pad2d_backward_out` |
| `at::reflection_pad2d_backward_outf` | `RbTorchAI.reflection_pad2d_backward_outf` |
| `at::reflection_pad2d_backward_symint_out` | `RbTorchAI.reflection_pad2d_backward_symint_out` |
| `at::reflection_pad2d_backward_symint_outf` | `RbTorchAI.reflection_pad2d_backward_symint_outf` |
| `at::reflection_pad2d_out` | `RbTorchAI.reflection_pad2d_out` |
| `at::reflection_pad2d_outf` | `RbTorchAI.reflection_pad2d_outf` |
| `at::reflection_pad2d_symint_out` | `RbTorchAI.reflection_pad2d_symint_out` |
| `at::reflection_pad2d_symint_outf` | `RbTorchAI.reflection_pad2d_symint_outf` |
| `at::reflection_pad3d_backward_out` | `RbTorchAI.reflection_pad3d_backward_out` |
| `at::reflection_pad3d_backward_outf` | `RbTorchAI.reflection_pad3d_backward_outf` |
| `at::reflection_pad3d_backward_symint_out` | `RbTorchAI.reflection_pad3d_backward_symint_out` |
| `at::reflection_pad3d_backward_symint_outf` | `RbTorchAI.reflection_pad3d_backward_symint_outf` |
| `at::reflection_pad3d_out` | `RbTorchAI.reflection_pad3d_out` |
| `at::reflection_pad3d_outf` | `RbTorchAI.reflection_pad3d_outf` |
| `at::reflection_pad3d_symint_out` | `RbTorchAI.reflection_pad3d_symint_out` |
| `at::reflection_pad3d_symint_outf` | `RbTorchAI.reflection_pad3d_symint_outf` |
| `at::relu6_` | `RbTorchAI.relu6_` |
| `at::relu_` | `RbTorchAI.relu_` |
| `at::relu_out` | `RbTorchAI.relu_out` |
| `at::relu_outf` | `RbTorchAI.relu_outf` |
| `at::remainder_out` | `RbTorchAI.remainder_out` |
| `at::remainder_outf` | `RbTorchAI.remainder_outf` |
| `at::renorm_out` | `RbTorchAI.renorm_out` |
| `at::renorm_outf` | `RbTorchAI.renorm_outf` |
| `at::repeat_interleave_out` | `RbTorchAI.repeat_interleave_out` |
| `at::repeat_interleave_outf` | `RbTorchAI.repeat_interleave_outf` |
| `at::repeat_interleave_symint_out` | `RbTorchAI.repeat_interleave_symint_out` |
| `at::repeat_interleave_symint_outf` | `RbTorchAI.repeat_interleave_symint_outf` |
| `at::repeat_out` | `RbTorchAI.repeat_out` |
| `at::repeat_outf` | `RbTorchAI.repeat_outf` |
| `at::repeat_symint_out` | `RbTorchAI.repeat_symint_out` |
| `at::repeat_symint_outf` | `RbTorchAI.repeat_symint_outf` |
| `at::replication_pad1d_backward_out` | `RbTorchAI.replication_pad1d_backward_out` |
| `at::replication_pad1d_backward_outf` | `RbTorchAI.replication_pad1d_backward_outf` |
| `at::replication_pad1d_backward_symint_out` | `RbTorchAI.replication_pad1d_backward_symint_out` |
| `at::replication_pad1d_backward_symint_outf` | `RbTorchAI.replication_pad1d_backward_symint_outf` |
| `at::replication_pad1d_out` | `RbTorchAI.replication_pad1d_out` |
| `at::replication_pad1d_outf` | `RbTorchAI.replication_pad1d_outf` |
| `at::replication_pad1d_symint_out` | `RbTorchAI.replication_pad1d_symint_out` |
| `at::replication_pad1d_symint_outf` | `RbTorchAI.replication_pad1d_symint_outf` |
| `at::replication_pad2d_backward_out` | `RbTorchAI.replication_pad2d_backward_out` |
| `at::replication_pad2d_backward_outf` | `RbTorchAI.replication_pad2d_backward_outf` |
| `at::replication_pad2d_backward_symint_out` | `RbTorchAI.replication_pad2d_backward_symint_out` |
| `at::replication_pad2d_backward_symint_outf` | `RbTorchAI.replication_pad2d_backward_symint_outf` |
| `at::replication_pad2d_out` | `RbTorchAI.replication_pad2d_out` |
| `at::replication_pad2d_outf` | `RbTorchAI.replication_pad2d_outf` |
| `at::replication_pad2d_symint_out` | `RbTorchAI.replication_pad2d_symint_out` |
| `at::replication_pad2d_symint_outf` | `RbTorchAI.replication_pad2d_symint_outf` |
| `at::replication_pad3d_backward_out` | `RbTorchAI.replication_pad3d_backward_out` |
| `at::replication_pad3d_backward_outf` | `RbTorchAI.replication_pad3d_backward_outf` |
| `at::replication_pad3d_backward_symint_out` | `RbTorchAI.replication_pad3d_backward_symint_out` |
| `at::replication_pad3d_backward_symint_outf` | `RbTorchAI.replication_pad3d_backward_symint_outf` |
| `at::replication_pad3d_out` | `RbTorchAI.replication_pad3d_out` |
| `at::replication_pad3d_outf` | `RbTorchAI.replication_pad3d_outf` |
| `at::replication_pad3d_symint_out` | `RbTorchAI.replication_pad3d_symint_out` |
| `at::replication_pad3d_symint_outf` | `RbTorchAI.replication_pad3d_symint_outf` |
| `at::resize_as_` | `RbTorchAI.resize_as_` |
| `at::resize_as_out` | `RbTorchAI.resize_as_out` |
| `at::resize_as_outf` | `RbTorchAI.resize_as_outf` |
| `at::resize_as_sparse_` | `RbTorchAI.resize_as_sparse_` |
| `at::resize_as_sparse_out` | `RbTorchAI.resize_as_sparse_out` |
| `at::resize_as_sparse_outf` | `RbTorchAI.resize_as_sparse_outf` |
| `at::resize_out` | `RbTorchAI.resize_out` |
| `at::resize_outf` | `RbTorchAI.resize_outf` |
| `at::resize_symint_out` | `RbTorchAI.resize_symint_out` |
| `at::resize_symint_outf` | `RbTorchAI.resize_symint_outf` |
| `at::roll_out` | `RbTorchAI.roll_out` |
| `at::roll_outf` | `RbTorchAI.roll_outf` |
| `at::roll_symint_out` | `RbTorchAI.roll_symint_out` |
| `at::roll_symint_outf` | `RbTorchAI.roll_symint_outf` |
| `at::rot90_out` | `RbTorchAI.rot90_out` |
| `at::rot90_outf` | `RbTorchAI.rot90_outf` |
| `at::round_` | `RbTorchAI.round_` |
| `at::round_out` | `RbTorchAI.round_out` |
| `at::round_outf` | `RbTorchAI.round_outf` |
| `at::row_indices_copy_out` | `RbTorchAI.row_indices_copy_out` |
| `at::row_indices_copy_outf` | `RbTorchAI.row_indices_copy_outf` |
| `at::row_stack_out` | `RbTorchAI.row_stack_out` |
| `at::row_stack_outf` | `RbTorchAI.row_stack_outf` |
| `at::rrelu_` | `RbTorchAI.rrelu_` |
| `at::rrelu_with_noise_` | `RbTorchAI.rrelu_with_noise_` |
| `at::rrelu_with_noise_backward_out` | `RbTorchAI.rrelu_with_noise_backward_out` |
| `at::rrelu_with_noise_backward_outf` | `RbTorchAI.rrelu_with_noise_backward_outf` |
| `at::rrelu_with_noise_out` | `RbTorchAI.rrelu_with_noise_out` |
| `at::rrelu_with_noise_outf` | `RbTorchAI.rrelu_with_noise_outf` |
| `at::rsqrt_` | `RbTorchAI.rsqrt_` |
| `at::rsqrt_out` | `RbTorchAI.rsqrt_out` |
| `at::rsqrt_outf` | `RbTorchAI.rsqrt_outf` |
| `at::rsub_out` | `RbTorchAI.rsub_out` |
| `at::rsub_outf` | `RbTorchAI.rsub_outf` |
| `at::scalar_tensor_out` | `RbTorchAI.scalar_tensor_out` |
| `at::scalar_tensor_outf` | `RbTorchAI.scalar_tensor_outf` |
| `at::scatter_add_out` | `RbTorchAI.scatter_add_out` |
| `at::scatter_add_outf` | `RbTorchAI.scatter_add_outf` |
| `at::scatter_out` | `RbTorchAI.scatter_out` |
| `at::scatter_outf` | `RbTorchAI.scatter_outf` |
| `at::scatter_reduce_out` | `RbTorchAI.scatter_reduce_out` |
| `at::scatter_reduce_outf` | `RbTorchAI.scatter_reduce_outf` |
| `at::searchsorted_out` | `RbTorchAI.searchsorted_out` |
| `at::searchsorted_outf` | `RbTorchAI.searchsorted_outf` |
| `at::segment_reduce_out` | `RbTorchAI.segment_reduce_out` |
| `at::segment_reduce_outf` | `RbTorchAI.segment_reduce_outf` |
| `at::select_backward_out` | `RbTorchAI.select_backward_out` |
| `at::select_backward_outf` | `RbTorchAI.select_backward_outf` |
| `at::select_backward_symint_out` | `RbTorchAI.select_backward_symint_out` |
| `at::select_backward_symint_outf` | `RbTorchAI.select_backward_symint_outf` |
| `at::select_copy_out` | `RbTorchAI.select_copy_out` |
| `at::select_copy_outf` | `RbTorchAI.select_copy_outf` |
| `at::select_copy_symint_out` | `RbTorchAI.select_copy_symint_out` |
| `at::select_copy_symint_outf` | `RbTorchAI.select_copy_symint_outf` |
| `at::select_scatter_out` | `RbTorchAI.select_scatter_out` |
| `at::select_scatter_outf` | `RbTorchAI.select_scatter_outf` |
| `at::select_scatter_symint_out` | `RbTorchAI.select_scatter_symint_out` |
| `at::select_scatter_symint_outf` | `RbTorchAI.select_scatter_symint_outf` |
| `at::selu_` | `RbTorchAI.selu_` |
| `at::set_out` | `RbTorchAI.set_out` |
| `at::set_outf` | `RbTorchAI.set_outf` |
| `at::set_symint_out` | `RbTorchAI.set_symint_out` |
| `at::set_symint_outf` | `RbTorchAI.set_symint_outf` |
| `at::sgn_out` | `RbTorchAI.sgn_out` |
| `at::sgn_outf` | `RbTorchAI.sgn_outf` |
| `at::sigmoid_` | `RbTorchAI.sigmoid_` |
| `at::sigmoid_backward_out` | `RbTorchAI.sigmoid_backward_out` |
| `at::sigmoid_backward_outf` | `RbTorchAI.sigmoid_backward_outf` |
| `at::sigmoid_out` | `RbTorchAI.sigmoid_out` |
| `at::sigmoid_outf` | `RbTorchAI.sigmoid_outf` |
| `at::sign_out` | `RbTorchAI.sign_out` |
| `at::sign_outf` | `RbTorchAI.sign_outf` |
| `at::signbit_out` | `RbTorchAI.signbit_out` |
| `at::signbit_outf` | `RbTorchAI.signbit_outf` |
| `at::silu_` | `RbTorchAI.silu_` |
| `at::silu_backward_out` | `RbTorchAI.silu_backward_out` |
| `at::silu_backward_outf` | `RbTorchAI.silu_backward_outf` |
| `at::silu_out` | `RbTorchAI.silu_out` |
| `at::silu_outf` | `RbTorchAI.silu_outf` |
| `at::sin_` | `RbTorchAI.sin_` |
| `at::sin_out` | `RbTorchAI.sin_out` |
| `at::sin_outf` | `RbTorchAI.sin_outf` |
| `at::sinc_` | `RbTorchAI.sinc_` |
| `at::sinc_out` | `RbTorchAI.sinc_out` |
| `at::sinc_outf` | `RbTorchAI.sinc_outf` |
| `at::sinh_` | `RbTorchAI.sinh_` |
| `at::sinh_out` | `RbTorchAI.sinh_out` |
| `at::sinh_outf` | `RbTorchAI.sinh_outf` |
| `at::slice_backward_out` | `RbTorchAI.slice_backward_out` |
| `at::slice_backward_outf` | `RbTorchAI.slice_backward_outf` |
| `at::slice_backward_symint_out` | `RbTorchAI.slice_backward_symint_out` |
| `at::slice_backward_symint_outf` | `RbTorchAI.slice_backward_symint_outf` |
| `at::slice_copy_out` | `RbTorchAI.slice_copy_out` |
| `at::slice_copy_outf` | `RbTorchAI.slice_copy_outf` |
| `at::slice_copy_symint_out` | `RbTorchAI.slice_copy_symint_out` |
| `at::slice_copy_symint_outf` | `RbTorchAI.slice_copy_symint_outf` |
| `at::slice_scatter_out` | `RbTorchAI.slice_scatter_out` |
| `at::slice_scatter_outf` | `RbTorchAI.slice_scatter_outf` |
| `at::slice_scatter_symint_out` | `RbTorchAI.slice_scatter_symint_out` |
| `at::slice_scatter_symint_outf` | `RbTorchAI.slice_scatter_symint_outf` |
| `at::slogdet_out` | `RbTorchAI.slogdet_out` |
| `at::slogdet_outf` | `RbTorchAI.slogdet_outf` |
| `at::slow_conv3d_forward_out` | `RbTorchAI.slow_conv3d_forward_out` |
| `at::slow_conv3d_forward_outf` | `RbTorchAI.slow_conv3d_forward_outf` |
| `at::slow_conv3d_forward_symint_out` | `RbTorchAI.slow_conv3d_forward_symint_out` |
| `at::slow_conv3d_forward_symint_outf` | `RbTorchAI.slow_conv3d_forward_symint_outf` |
| `at::slow_conv3d_out` | `RbTorchAI.slow_conv3d_out` |
| `at::slow_conv3d_outf` | `RbTorchAI.slow_conv3d_outf` |
| `at::slow_conv3d_symint_out` | `RbTorchAI.slow_conv3d_symint_out` |
| `at::slow_conv3d_symint_outf` | `RbTorchAI.slow_conv3d_symint_outf` |
| `at::slow_conv_dilated2d_out` | `RbTorchAI.slow_conv_dilated2d_out` |
| `at::slow_conv_dilated2d_outf` | `RbTorchAI.slow_conv_dilated2d_outf` |
| `at::slow_conv_dilated2d_symint_out` | `RbTorchAI.slow_conv_dilated2d_symint_out` |
| `at::slow_conv_dilated2d_symint_outf` | `RbTorchAI.slow_conv_dilated2d_symint_outf` |
| `at::slow_conv_dilated3d_out` | `RbTorchAI.slow_conv_dilated3d_out` |
| `at::slow_conv_dilated3d_outf` | `RbTorchAI.slow_conv_dilated3d_outf` |
| `at::slow_conv_dilated3d_symint_out` | `RbTorchAI.slow_conv_dilated3d_symint_out` |
| `at::slow_conv_dilated3d_symint_outf` | `RbTorchAI.slow_conv_dilated3d_symint_outf` |
| `at::slow_conv_transpose2d_out` | `RbTorchAI.slow_conv_transpose2d_out` |
| `at::slow_conv_transpose2d_outf` | `RbTorchAI.slow_conv_transpose2d_outf` |
| `at::slow_conv_transpose2d_symint_out` | `RbTorchAI.slow_conv_transpose2d_symint_out` |
| `at::slow_conv_transpose2d_symint_outf` | `RbTorchAI.slow_conv_transpose2d_symint_outf` |
| `at::slow_conv_transpose3d_out` | `RbTorchAI.slow_conv_transpose3d_out` |
| `at::slow_conv_transpose3d_outf` | `RbTorchAI.slow_conv_transpose3d_outf` |
| `at::slow_conv_transpose3d_symint_out` | `RbTorchAI.slow_conv_transpose3d_symint_out` |
| `at::slow_conv_transpose3d_symint_outf` | `RbTorchAI.slow_conv_transpose3d_symint_outf` |
| `at::smooth_l1_loss_backward_out` | `RbTorchAI.smooth_l1_loss_backward_out` |
| `at::smooth_l1_loss_backward_outf` | `RbTorchAI.smooth_l1_loss_backward_outf` |
| `at::smooth_l1_loss_out` | `RbTorchAI.smooth_l1_loss_out` |
| `at::smooth_l1_loss_outf` | `RbTorchAI.smooth_l1_loss_outf` |
| `at::soft_margin_loss_backward_out` | `RbTorchAI.soft_margin_loss_backward_out` |
| `at::soft_margin_loss_backward_outf` | `RbTorchAI.soft_margin_loss_backward_outf` |
| `at::soft_margin_loss_out` | `RbTorchAI.soft_margin_loss_out` |
| `at::soft_margin_loss_outf` | `RbTorchAI.soft_margin_loss_outf` |
| `at::softmax_out` | `RbTorchAI.softmax_out` |
| `at::softmax_outf` | `RbTorchAI.softmax_outf` |
| `at::softplus_backward_out` | `RbTorchAI.softplus_backward_out` |
| `at::softplus_backward_outf` | `RbTorchAI.softplus_backward_outf` |
| `at::softplus_out` | `RbTorchAI.softplus_out` |
| `at::softplus_outf` | `RbTorchAI.softplus_outf` |
| `at::softshrink_backward_out` | `RbTorchAI.softshrink_backward_out` |
| `at::softshrink_backward_outf` | `RbTorchAI.softshrink_backward_outf` |
| `at::softshrink_out` | `RbTorchAI.softshrink_out` |
| `at::softshrink_outf` | `RbTorchAI.softshrink_outf` |
| `at::sort_out` | `RbTorchAI.sort_out` |
| `at::sort_outf` | `RbTorchAI.sort_outf` |
| `at::sparse_coo_tensor_out` | `RbTorchAI.sparse_coo_tensor_out` |
| `at::sparse_coo_tensor_outf` | `RbTorchAI.sparse_coo_tensor_outf` |
| `at::sparse_mask_out` | `RbTorchAI.sparse_mask_out` |
| `at::sparse_mask_outf` | `RbTorchAI.sparse_mask_outf` |
| `at::sparse_resize_and_clear_out` | `RbTorchAI.sparse_resize_and_clear_out` |
| `at::sparse_resize_and_clear_outf` | `RbTorchAI.sparse_resize_and_clear_outf` |
| `at::sparse_resize_out` | `RbTorchAI.sparse_resize_out` |
| `at::sparse_resize_outf` | `RbTorchAI.sparse_resize_outf` |
| `at::sparse_sampled_addmm_out` | `RbTorchAI.sparse_sampled_addmm_out` |
| `at::sparse_sampled_addmm_outf` | `RbTorchAI.sparse_sampled_addmm_outf` |
| `at::special_airy_ai_out` | `RbTorchAI.special_airy_ai_out` |
| `at::special_airy_ai_outf` | `RbTorchAI.special_airy_ai_outf` |
| `at::special_bessel_j0_out` | `RbTorchAI.special_bessel_j0_out` |
| `at::special_bessel_j0_outf` | `RbTorchAI.special_bessel_j0_outf` |
| `at::special_bessel_j1_out` | `RbTorchAI.special_bessel_j1_out` |
| `at::special_bessel_j1_outf` | `RbTorchAI.special_bessel_j1_outf` |
| `at::special_bessel_y0_out` | `RbTorchAI.special_bessel_y0_out` |
| `at::special_bessel_y0_outf` | `RbTorchAI.special_bessel_y0_outf` |
| `at::special_bessel_y1_out` | `RbTorchAI.special_bessel_y1_out` |
| `at::special_bessel_y1_outf` | `RbTorchAI.special_bessel_y1_outf` |
| `at::special_chebyshev_polynomial_t_out` | `RbTorchAI.special_chebyshev_polynomial_t_out` |
| `at::special_chebyshev_polynomial_t_outf` | `RbTorchAI.special_chebyshev_polynomial_t_outf` |
| `at::special_chebyshev_polynomial_u_out` | `RbTorchAI.special_chebyshev_polynomial_u_out` |
| `at::special_chebyshev_polynomial_u_outf` | `RbTorchAI.special_chebyshev_polynomial_u_outf` |
| `at::special_chebyshev_polynomial_v_out` | `RbTorchAI.special_chebyshev_polynomial_v_out` |
| `at::special_chebyshev_polynomial_v_outf` | `RbTorchAI.special_chebyshev_polynomial_v_outf` |
| `at::special_chebyshev_polynomial_w_out` | `RbTorchAI.special_chebyshev_polynomial_w_out` |
| `at::special_chebyshev_polynomial_w_outf` | `RbTorchAI.special_chebyshev_polynomial_w_outf` |
| `at::special_digamma_out` | `RbTorchAI.special_digamma_out` |
| `at::special_digamma_outf` | `RbTorchAI.special_digamma_outf` |
| `at::special_entr_out` | `RbTorchAI.special_entr_out` |
| `at::special_entr_outf` | `RbTorchAI.special_entr_outf` |
| `at::special_erf_out` | `RbTorchAI.special_erf_out` |
| `at::special_erf_outf` | `RbTorchAI.special_erf_outf` |
| `at::special_erfc_out` | `RbTorchAI.special_erfc_out` |
| `at::special_erfc_outf` | `RbTorchAI.special_erfc_outf` |
| `at::special_erfcx_out` | `RbTorchAI.special_erfcx_out` |
| `at::special_erfcx_outf` | `RbTorchAI.special_erfcx_outf` |
| `at::special_erfinv_out` | `RbTorchAI.special_erfinv_out` |
| `at::special_erfinv_outf` | `RbTorchAI.special_erfinv_outf` |
| `at::special_exp2_out` | `RbTorchAI.special_exp2_out` |
| `at::special_exp2_outf` | `RbTorchAI.special_exp2_outf` |
| `at::special_expit_out` | `RbTorchAI.special_expit_out` |
| `at::special_expit_outf` | `RbTorchAI.special_expit_outf` |
| `at::special_expm1_out` | `RbTorchAI.special_expm1_out` |
| `at::special_expm1_outf` | `RbTorchAI.special_expm1_outf` |
| `at::special_gammainc_out` | `RbTorchAI.special_gammainc_out` |
| `at::special_gammainc_outf` | `RbTorchAI.special_gammainc_outf` |
| `at::special_gammaincc_out` | `RbTorchAI.special_gammaincc_out` |
| `at::special_gammaincc_outf` | `RbTorchAI.special_gammaincc_outf` |
| `at::special_gammaln_out` | `RbTorchAI.special_gammaln_out` |
| `at::special_gammaln_outf` | `RbTorchAI.special_gammaln_outf` |
| `at::special_hermite_polynomial_h_out` | `RbTorchAI.special_hermite_polynomial_h_out` |
| `at::special_hermite_polynomial_h_outf` | `RbTorchAI.special_hermite_polynomial_h_outf` |
| `at::special_hermite_polynomial_he_out` | `RbTorchAI.special_hermite_polynomial_he_out` |
| `at::special_hermite_polynomial_he_outf` | `RbTorchAI.special_hermite_polynomial_he_outf` |
| `at::special_i0_out` | `RbTorchAI.special_i0_out` |
| `at::special_i0_outf` | `RbTorchAI.special_i0_outf` |
| `at::special_i0e_out` | `RbTorchAI.special_i0e_out` |
| `at::special_i0e_outf` | `RbTorchAI.special_i0e_outf` |
| `at::special_i1_out` | `RbTorchAI.special_i1_out` |
| `at::special_i1_outf` | `RbTorchAI.special_i1_outf` |
| `at::special_i1e_out` | `RbTorchAI.special_i1e_out` |
| `at::special_i1e_outf` | `RbTorchAI.special_i1e_outf` |
| `at::special_laguerre_polynomial_l_out` | `RbTorchAI.special_laguerre_polynomial_l_out` |
| `at::special_laguerre_polynomial_l_outf` | `RbTorchAI.special_laguerre_polynomial_l_outf` |
| `at::special_legendre_polynomial_p_out` | `RbTorchAI.special_legendre_polynomial_p_out` |
| `at::special_legendre_polynomial_p_outf` | `RbTorchAI.special_legendre_polynomial_p_outf` |
| `at::special_log1p_out` | `RbTorchAI.special_log1p_out` |
| `at::special_log1p_outf` | `RbTorchAI.special_log1p_outf` |
| `at::special_log_ndtr_out` | `RbTorchAI.special_log_ndtr_out` |
| `at::special_log_ndtr_outf` | `RbTorchAI.special_log_ndtr_outf` |
| `at::special_logit_out` | `RbTorchAI.special_logit_out` |
| `at::special_logit_outf` | `RbTorchAI.special_logit_outf` |
| `at::special_logsumexp_out` | `RbTorchAI.special_logsumexp_out` |
| `at::special_logsumexp_outf` | `RbTorchAI.special_logsumexp_outf` |
| `at::special_modified_bessel_i0_out` | `RbTorchAI.special_modified_bessel_i0_out` |
| `at::special_modified_bessel_i0_outf` | `RbTorchAI.special_modified_bessel_i0_outf` |
| `at::special_modified_bessel_i1_out` | `RbTorchAI.special_modified_bessel_i1_out` |
| `at::special_modified_bessel_i1_outf` | `RbTorchAI.special_modified_bessel_i1_outf` |
| `at::special_modified_bessel_k0_out` | `RbTorchAI.special_modified_bessel_k0_out` |
| `at::special_modified_bessel_k0_outf` | `RbTorchAI.special_modified_bessel_k0_outf` |
| `at::special_modified_bessel_k1_out` | `RbTorchAI.special_modified_bessel_k1_out` |
| `at::special_modified_bessel_k1_outf` | `RbTorchAI.special_modified_bessel_k1_outf` |
| `at::special_multigammaln_out` | `RbTorchAI.special_multigammaln_out` |
| `at::special_multigammaln_outf` | `RbTorchAI.special_multigammaln_outf` |
| `at::special_ndtr_out` | `RbTorchAI.special_ndtr_out` |
| `at::special_ndtr_outf` | `RbTorchAI.special_ndtr_outf` |
| `at::special_ndtri_out` | `RbTorchAI.special_ndtri_out` |
| `at::special_ndtri_outf` | `RbTorchAI.special_ndtri_outf` |
| `at::special_polygamma_out` | `RbTorchAI.special_polygamma_out` |
| `at::special_polygamma_outf` | `RbTorchAI.special_polygamma_outf` |
| `at::special_psi_out` | `RbTorchAI.special_psi_out` |
| `at::special_psi_outf` | `RbTorchAI.special_psi_outf` |
| `at::special_round_out` | `RbTorchAI.special_round_out` |
| `at::special_round_outf` | `RbTorchAI.special_round_outf` |
| `at::special_scaled_modified_bessel_k0_out` | `RbTorchAI.special_scaled_modified_bessel_k0_out` |
| `at::special_scaled_modified_bessel_k0_outf` | `RbTorchAI.special_scaled_modified_bessel_k0_outf` |
| `at::special_scaled_modified_bessel_k1_out` | `RbTorchAI.special_scaled_modified_bessel_k1_out` |
| `at::special_scaled_modified_bessel_k1_outf` | `RbTorchAI.special_scaled_modified_bessel_k1_outf` |
| `at::special_shifted_chebyshev_polynomial_t_out` | `RbTorchAI.special_shifted_chebyshev_polynomial_t_out` |
| `at::special_shifted_chebyshev_polynomial_t_outf` | `RbTorchAI.special_shifted_chebyshev_polynomial_t_outf` |
| `at::special_shifted_chebyshev_polynomial_u_out` | `RbTorchAI.special_shifted_chebyshev_polynomial_u_out` |
| `at::special_shifted_chebyshev_polynomial_u_outf` | `RbTorchAI.special_shifted_chebyshev_polynomial_u_outf` |
| `at::special_shifted_chebyshev_polynomial_v_out` | `RbTorchAI.special_shifted_chebyshev_polynomial_v_out` |
| `at::special_shifted_chebyshev_polynomial_v_outf` | `RbTorchAI.special_shifted_chebyshev_polynomial_v_outf` |
| `at::special_shifted_chebyshev_polynomial_w_out` | `RbTorchAI.special_shifted_chebyshev_polynomial_w_out` |
| `at::special_shifted_chebyshev_polynomial_w_outf` | `RbTorchAI.special_shifted_chebyshev_polynomial_w_outf` |
| `at::special_sinc_out` | `RbTorchAI.special_sinc_out` |
| `at::special_sinc_outf` | `RbTorchAI.special_sinc_outf` |
| `at::special_spherical_bessel_j0_out` | `RbTorchAI.special_spherical_bessel_j0_out` |
| `at::special_spherical_bessel_j0_outf` | `RbTorchAI.special_spherical_bessel_j0_outf` |
| `at::special_xlog1py_out` | `RbTorchAI.special_xlog1py_out` |
| `at::special_xlog1py_outf` | `RbTorchAI.special_xlog1py_outf` |
| `at::special_xlogy_out` | `RbTorchAI.special_xlogy_out` |
| `at::special_xlogy_outf` | `RbTorchAI.special_xlogy_outf` |
| `at::special_zeta_out` | `RbTorchAI.special_zeta_out` |
| `at::special_zeta_outf` | `RbTorchAI.special_zeta_outf` |
| `at::split_copy_out` | `RbTorchAI.split_copy_out` |
| `at::split_copy_outf` | `RbTorchAI.split_copy_outf` |
| `at::split_copy_symint_out` | `RbTorchAI.split_copy_symint_out` |
| `at::split_copy_symint_outf` | `RbTorchAI.split_copy_symint_outf` |
| `at::split_with_sizes_copy_out` | `RbTorchAI.split_with_sizes_copy_out` |
| `at::split_with_sizes_copy_outf` | `RbTorchAI.split_with_sizes_copy_outf` |
| `at::split_with_sizes_copy_symint_out` | `RbTorchAI.split_with_sizes_copy_symint_out` |
| `at::split_with_sizes_copy_symint_outf` | `RbTorchAI.split_with_sizes_copy_symint_outf` |
| `at::sqrt_` | `RbTorchAI.sqrt_` |
| `at::sqrt_out` | `RbTorchAI.sqrt_out` |
| `at::sqrt_outf` | `RbTorchAI.sqrt_outf` |
| `at::square_` | `RbTorchAI.square_` |
| `at::square_out` | `RbTorchAI.square_out` |
| `at::square_outf` | `RbTorchAI.square_outf` |
| `at::squeeze_copy_out` | `RbTorchAI.squeeze_copy_out` |
| `at::squeeze_copy_outf` | `RbTorchAI.squeeze_copy_outf` |
| `at::sspaddmm_out` | `RbTorchAI.sspaddmm_out` |
| `at::sspaddmm_outf` | `RbTorchAI.sspaddmm_outf` |
| `at::stack_out` | `RbTorchAI.stack_out` |
| `at::stack_outf` | `RbTorchAI.stack_outf` |
| `at::std_mean_out` | `RbTorchAI.std_mean_out` |
| `at::std_mean_outf` | `RbTorchAI.std_mean_outf` |
| `at::std_out` | `RbTorchAI.std_out` |
| `at::std_outf` | `RbTorchAI.std_outf` |
| `at::sub_out` | `RbTorchAI.sub_out` |
| `at::sub_outf` | `RbTorchAI.sub_outf` |
| `at::subtract_out` | `RbTorchAI.subtract_out` |
| `at::subtract_outf` | `RbTorchAI.subtract_outf` |
| `at::sum_out` | `RbTorchAI.sum_out` |
| `at::sum_outf` | `RbTorchAI.sum_outf` |
| `at::svd_out` | `RbTorchAI.svd_out` |
| `at::svd_outf` | `RbTorchAI.svd_outf` |
| `at::t_copy_out` | `RbTorchAI.t_copy_out` |
| `at::t_copy_outf` | `RbTorchAI.t_copy_outf` |
| `at::take_along_dim_out` | `RbTorchAI.take_along_dim_out` |
| `at::take_along_dim_outf` | `RbTorchAI.take_along_dim_outf` |
| `at::take_out` | `RbTorchAI.take_out` |
| `at::take_outf` | `RbTorchAI.take_outf` |
| `at::tan_` | `RbTorchAI.tan_` |
| `at::tan_out` | `RbTorchAI.tan_out` |
| `at::tan_outf` | `RbTorchAI.tan_outf` |
| `at::tanh_` | `RbTorchAI.tanh_` |
| `at::tanh_backward_out` | `RbTorchAI.tanh_backward_out` |
| `at::tanh_backward_outf` | `RbTorchAI.tanh_backward_outf` |
| `at::tanh_out` | `RbTorchAI.tanh_out` |
| `at::tanh_outf` | `RbTorchAI.tanh_outf` |
| `at::tensordot_out` | `RbTorchAI.tensordot_out` |
| `at::tensordot_outf` | `RbTorchAI.tensordot_outf` |
| `at::thnn_conv2d_out` | `RbTorchAI.thnn_conv2d_out` |
| `at::thnn_conv2d_outf` | `RbTorchAI.thnn_conv2d_outf` |
| `at::thnn_conv2d_symint_out` | `RbTorchAI.thnn_conv2d_symint_out` |
| `at::thnn_conv2d_symint_outf` | `RbTorchAI.thnn_conv2d_symint_outf` |
| `at::threshold_` | `RbTorchAI.threshold_` |
| `at::threshold_backward_out` | `RbTorchAI.threshold_backward_out` |
| `at::threshold_backward_outf` | `RbTorchAI.threshold_backward_outf` |
| `at::threshold_out` | `RbTorchAI.threshold_out` |
| `at::threshold_outf` | `RbTorchAI.threshold_outf` |
| `at::to_mkldnn_out` | `RbTorchAI.to_mkldnn_out` |
| `at::to_mkldnn_outf` | `RbTorchAI.to_mkldnn_outf` |
| `at::to_padded_tensor_out` | `RbTorchAI.to_padded_tensor_out` |
| `at::to_padded_tensor_outf` | `RbTorchAI.to_padded_tensor_outf` |
| `at::to_padded_tensor_symint_out` | `RbTorchAI.to_padded_tensor_symint_out` |
| `at::to_padded_tensor_symint_outf` | `RbTorchAI.to_padded_tensor_symint_outf` |
| `at::topk_out` | `RbTorchAI.topk_out` |
| `at::topk_outf` | `RbTorchAI.topk_outf` |
| `at::topk_symint_out` | `RbTorchAI.topk_symint_out` |
| `at::topk_symint_outf` | `RbTorchAI.topk_symint_outf` |
| `at::trace_out` | `RbTorchAI.trace_out` |
| `at::trace_outf` | `RbTorchAI.trace_outf` |
| `at::transpose_copy_out` | `RbTorchAI.transpose_copy_out` |
| `at::transpose_copy_outf` | `RbTorchAI.transpose_copy_outf` |
| `at::triangular_solve_out` | `RbTorchAI.triangular_solve_out` |
| `at::triangular_solve_outf` | `RbTorchAI.triangular_solve_outf` |
| `at::tril_indices_out` | `RbTorchAI.tril_indices_out` |
| `at::tril_indices_outf` | `RbTorchAI.tril_indices_outf` |
| `at::tril_out` | `RbTorchAI.tril_out` |
| `at::tril_outf` | `RbTorchAI.tril_outf` |
| `at::triu_indices_out` | `RbTorchAI.triu_indices_out` |
| `at::triu_indices_outf` | `RbTorchAI.triu_indices_outf` |
| `at::triu_out` | `RbTorchAI.triu_out` |
| `at::triu_outf` | `RbTorchAI.triu_outf` |
| `at::true_divide_out` | `RbTorchAI.true_divide_out` |
| `at::true_divide_outf` | `RbTorchAI.true_divide_outf` |
| `at::trunc_` | `RbTorchAI.trunc_` |
| `at::trunc_out` | `RbTorchAI.trunc_out` |
| `at::trunc_outf` | `RbTorchAI.trunc_outf` |
| `at::unbind_copy_out` | `RbTorchAI.unbind_copy_out` |
| `at::unbind_copy_outf` | `RbTorchAI.unbind_copy_outf` |
| `at::unfold_backward_out` | `RbTorchAI.unfold_backward_out` |
| `at::unfold_backward_outf` | `RbTorchAI.unfold_backward_outf` |
| `at::unfold_backward_symint_out` | `RbTorchAI.unfold_backward_symint_out` |
| `at::unfold_backward_symint_outf` | `RbTorchAI.unfold_backward_symint_outf` |
| `at::unfold_copy_out` | `RbTorchAI.unfold_copy_out` |
| `at::unfold_copy_outf` | `RbTorchAI.unfold_copy_outf` |
| `at::uniform_out` | `RbTorchAI.uniform_out` |
| `at::uniform_outf` | `RbTorchAI.uniform_outf` |
| `at::unique_consecutive_out` | `RbTorchAI.unique_consecutive_out` |
| `at::unique_consecutive_outf` | `RbTorchAI.unique_consecutive_outf` |
| `at::unique_dim_consecutive_out` | `RbTorchAI.unique_dim_consecutive_out` |
| `at::unique_dim_consecutive_outf` | `RbTorchAI.unique_dim_consecutive_outf` |
| `at::unique_dim_out` | `RbTorchAI.unique_dim_out` |
| `at::unique_dim_outf` | `RbTorchAI.unique_dim_outf` |
| `at::unsafe_split_out` | `RbTorchAI.unsafe_split_out` |
| `at::unsafe_split_outf` | `RbTorchAI.unsafe_split_outf` |
| `at::unsafe_split_symint_out` | `RbTorchAI.unsafe_split_symint_out` |
| `at::unsafe_split_symint_outf` | `RbTorchAI.unsafe_split_symint_outf` |
| `at::unsafe_split_with_sizes_out` | `RbTorchAI.unsafe_split_with_sizes_out` |
| `at::unsafe_split_with_sizes_outf` | `RbTorchAI.unsafe_split_with_sizes_outf` |
| `at::unsafe_split_with_sizes_symint_out` | `RbTorchAI.unsafe_split_with_sizes_symint_out` |
| `at::unsafe_split_with_sizes_symint_outf` | `RbTorchAI.unsafe_split_with_sizes_symint_outf` |
| `at::unsqueeze_copy_out` | `RbTorchAI.unsqueeze_copy_out` |
| `at::unsqueeze_copy_outf` | `RbTorchAI.unsqueeze_copy_outf` |
| `at::upsample_bicubic2d_backward_out` | `RbTorchAI.upsample_bicubic2d_backward_out` |
| `at::upsample_bicubic2d_backward_outf` | `RbTorchAI.upsample_bicubic2d_backward_outf` |
| `at::upsample_bicubic2d_backward_symint_out` | `RbTorchAI.upsample_bicubic2d_backward_symint_out` |
| `at::upsample_bicubic2d_backward_symint_outf` | `RbTorchAI.upsample_bicubic2d_backward_symint_outf` |
| `at::upsample_bicubic2d_out` | `RbTorchAI.upsample_bicubic2d_out` |
| `at::upsample_bicubic2d_outf` | `RbTorchAI.upsample_bicubic2d_outf` |
| `at::upsample_bicubic2d_symint_out` | `RbTorchAI.upsample_bicubic2d_symint_out` |
| `at::upsample_bicubic2d_symint_outf` | `RbTorchAI.upsample_bicubic2d_symint_outf` |
| `at::upsample_bilinear2d_backward_out` | `RbTorchAI.upsample_bilinear2d_backward_out` |
| `at::upsample_bilinear2d_backward_outf` | `RbTorchAI.upsample_bilinear2d_backward_outf` |
| `at::upsample_bilinear2d_backward_symint_out` | `RbTorchAI.upsample_bilinear2d_backward_symint_out` |
| `at::upsample_bilinear2d_backward_symint_outf` | `RbTorchAI.upsample_bilinear2d_backward_symint_outf` |
| `at::upsample_bilinear2d_out` | `RbTorchAI.upsample_bilinear2d_out` |
| `at::upsample_bilinear2d_outf` | `RbTorchAI.upsample_bilinear2d_outf` |
| `at::upsample_bilinear2d_symint_out` | `RbTorchAI.upsample_bilinear2d_symint_out` |
| `at::upsample_bilinear2d_symint_outf` | `RbTorchAI.upsample_bilinear2d_symint_outf` |
| `at::upsample_linear1d_backward_out` | `RbTorchAI.upsample_linear1d_backward_out` |
| `at::upsample_linear1d_backward_outf` | `RbTorchAI.upsample_linear1d_backward_outf` |
| `at::upsample_linear1d_backward_symint_out` | `RbTorchAI.upsample_linear1d_backward_symint_out` |
| `at::upsample_linear1d_backward_symint_outf` | `RbTorchAI.upsample_linear1d_backward_symint_outf` |
| `at::upsample_linear1d_out` | `RbTorchAI.upsample_linear1d_out` |
| `at::upsample_linear1d_outf` | `RbTorchAI.upsample_linear1d_outf` |
| `at::upsample_linear1d_symint_out` | `RbTorchAI.upsample_linear1d_symint_out` |
| `at::upsample_linear1d_symint_outf` | `RbTorchAI.upsample_linear1d_symint_outf` |
| `at::upsample_nearest1d_backward_out` | `RbTorchAI.upsample_nearest1d_backward_out` |
| `at::upsample_nearest1d_backward_outf` | `RbTorchAI.upsample_nearest1d_backward_outf` |
| `at::upsample_nearest1d_backward_symint_out` | `RbTorchAI.upsample_nearest1d_backward_symint_out` |
| `at::upsample_nearest1d_backward_symint_outf` | `RbTorchAI.upsample_nearest1d_backward_symint_outf` |
| `at::upsample_nearest1d_out` | `RbTorchAI.upsample_nearest1d_out` |
| `at::upsample_nearest1d_outf` | `RbTorchAI.upsample_nearest1d_outf` |
| `at::upsample_nearest1d_symint_out` | `RbTorchAI.upsample_nearest1d_symint_out` |
| `at::upsample_nearest1d_symint_outf` | `RbTorchAI.upsample_nearest1d_symint_outf` |
| `at::upsample_nearest2d_backward_out` | `RbTorchAI.upsample_nearest2d_backward_out` |
| `at::upsample_nearest2d_backward_outf` | `RbTorchAI.upsample_nearest2d_backward_outf` |
| `at::upsample_nearest2d_backward_symint_out` | `RbTorchAI.upsample_nearest2d_backward_symint_out` |
| `at::upsample_nearest2d_backward_symint_outf` | `RbTorchAI.upsample_nearest2d_backward_symint_outf` |
| `at::upsample_nearest2d_out` | `RbTorchAI.upsample_nearest2d_out` |
| `at::upsample_nearest2d_outf` | `RbTorchAI.upsample_nearest2d_outf` |
| `at::upsample_nearest2d_symint_out` | `RbTorchAI.upsample_nearest2d_symint_out` |
| `at::upsample_nearest2d_symint_outf` | `RbTorchAI.upsample_nearest2d_symint_outf` |
| `at::upsample_nearest3d_backward_out` | `RbTorchAI.upsample_nearest3d_backward_out` |
| `at::upsample_nearest3d_backward_outf` | `RbTorchAI.upsample_nearest3d_backward_outf` |
| `at::upsample_nearest3d_backward_symint_out` | `RbTorchAI.upsample_nearest3d_backward_symint_out` |
| `at::upsample_nearest3d_backward_symint_outf` | `RbTorchAI.upsample_nearest3d_backward_symint_outf` |
| `at::upsample_nearest3d_out` | `RbTorchAI.upsample_nearest3d_out` |
| `at::upsample_nearest3d_outf` | `RbTorchAI.upsample_nearest3d_outf` |
| `at::upsample_nearest3d_symint_out` | `RbTorchAI.upsample_nearest3d_symint_out` |
| `at::upsample_nearest3d_symint_outf` | `RbTorchAI.upsample_nearest3d_symint_outf` |
| `at::upsample_trilinear3d_backward_out` | `RbTorchAI.upsample_trilinear3d_backward_out` |
| `at::upsample_trilinear3d_backward_outf` | `RbTorchAI.upsample_trilinear3d_backward_outf` |
| `at::upsample_trilinear3d_backward_symint_out` | `RbTorchAI.upsample_trilinear3d_backward_symint_out` |
| `at::upsample_trilinear3d_backward_symint_outf` | `RbTorchAI.upsample_trilinear3d_backward_symint_outf` |
| `at::upsample_trilinear3d_out` | `RbTorchAI.upsample_trilinear3d_out` |
| `at::upsample_trilinear3d_outf` | `RbTorchAI.upsample_trilinear3d_outf` |
| `at::upsample_trilinear3d_symint_out` | `RbTorchAI.upsample_trilinear3d_symint_out` |
| `at::upsample_trilinear3d_symint_outf` | `RbTorchAI.upsample_trilinear3d_symint_outf` |
| `at::values_copy_out` | `RbTorchAI.values_copy_out` |
| `at::values_copy_outf` | `RbTorchAI.values_copy_outf` |
| `at::var_mean_out` | `RbTorchAI.var_mean_out` |
| `at::var_mean_outf` | `RbTorchAI.var_mean_outf` |
| `at::var_out` | `RbTorchAI.var_out` |
| `at::var_outf` | `RbTorchAI.var_outf` |
| `at::vdot_out` | `RbTorchAI.vdot_out` |
| `at::vdot_outf` | `RbTorchAI.vdot_outf` |
| `at::view_as_complex_copy_out` | `RbTorchAI.view_as_complex_copy_out` |
| `at::view_as_complex_copy_outf` | `RbTorchAI.view_as_complex_copy_outf` |
| `at::view_as_real_copy_out` | `RbTorchAI.view_as_real_copy_out` |
| `at::view_as_real_copy_outf` | `RbTorchAI.view_as_real_copy_outf` |
| `at::view_copy_out` | `RbTorchAI.view_copy_out` |
| `at::view_copy_outf` | `RbTorchAI.view_copy_outf` |
| `at::view_copy_symint_out` | `RbTorchAI.view_copy_symint_out` |
| `at::view_copy_symint_outf` | `RbTorchAI.view_copy_symint_outf` |
| `at::vstack_out` | `RbTorchAI.vstack_out` |
| `at::vstack_outf` | `RbTorchAI.vstack_outf` |
| `at::where_out` | `RbTorchAI.where_out` |
| `at::where_outf` | `RbTorchAI.where_outf` |
| `at::xlogy_` | `RbTorchAI.xlogy_` |
| `at::xlogy_out` | `RbTorchAI.xlogy_out` |
| `at::xlogy_outf` | `RbTorchAI.xlogy_outf` |
| `at::zero_` | `RbTorchAI.zero_` |
| `at::zero_out` | `RbTorchAI.zero_out` |
| `at::zero_outf` | `RbTorchAI.zero_outf` |
| `at::zeros_like_out` | `RbTorchAI.zeros_like_out` |
| `at::zeros_like_outf` | `RbTorchAI.zeros_like_outf` |
| `at::zeros_out` | `RbTorchAI.zeros_out` |
| `at::zeros_outf` | `RbTorchAI.zeros_outf` |
| `at::zeros_symint_out` | `RbTorchAI.zeros_symint_out` |
| `at::zeros_symint_outf` | `RbTorchAI.zeros_symint_outf` |

## 0.4 — Typy c10 i autograd (0.4.0)

Z pierwotnych 140 pozycji 79 ma mapowanie dla CPU, 30 dotyczy osłon CUDA
obsługiwanych przez mechanizmy c10 i wymaga weryfikacji sprzętowej.
Test nazw sprawdza te 109 mapowań. Testy wyników obejmują wybrane operacje CPU.
Dodatkowo udostępniono Tensor#backward, Tensor#grad i InferenceMode.is_enabled.
Funkcja apply jest statyczna w C++, dlatego wywołuje się ją na klasie Ruby.

Pozostałe 31 wierszy zachowano dla audytu oryginalnego indeksu dokumentacji.
Deskryptory at::native są wewnętrzne, a przypisania osłon i kontekstu są usunięte
w C++. Audyt 0.9 wykazał, że pięć metod strażników można odwzorować przez c10.
Przypisanie InferenceMode jest usunięte. Nie liczymy adapterów jako stabilnego ABI.

| PyTorch C++ | Ruby | Status |
|---|---|---|
| `at::Scalar::Scalar` | `RbTorchAI::Scalar.new` | CPU |
| `at::Scalar::isFloatingPoint` | `RbTorchAI::Scalar#is_floating_point` | CPU |
| `at::Scalar::isIntegral` | `RbTorchAI::Scalar#is_integral` | CPU |
| `at::TensorOptions::TensorOptions` | `RbTorchAI::TensorOptions.new` | CPU |
| `at::TensorOptions::dtype` | `RbTorchAI::TensorOptions#dtype` | CPU |
| `at::native::ActivationDescriptor::set` | `RbTorchAI::Native::ActivationDescriptor#set` | Wewnętrzne cuDNN |
| `at::native::CTCLossDescriptor::set` | `RbTorchAI::Native::CTCLossDescriptor#set` | Wewnętrzne cuDNN |
| `at::native::CTCLossDescriptor::setEx` | `RbTorchAI::Native::CTCLossDescriptor#set_ex` | Wewnętrzne cuDNN |
| `at::native::CTCLossDescriptor::set_v8_v9` | `RbTorchAI::Native::CTCLossDescriptor#set_v8_v9` | Wewnętrzne cuDNN |
| `at::native::ConvolutionDescriptor::set` | `RbTorchAI::Native::ConvolutionDescriptor#set` | Wewnętrzne cuDNN |
| `at::native::Descriptor::desc` | `RbTorchAI::Native::Descriptor#desc` | Wewnętrzne cuDNN |
| `at::native::Descriptor::mut_desc` | `RbTorchAI::Native::Descriptor#mut_desc` | Wewnętrzne cuDNN |
| `at::native::DropoutDescriptor::initialize_rng` | `RbTorchAI::Native::DropoutDescriptor#initialize_rng` | Wewnętrzne cuDNN |
| `at::native::DropoutDescriptor::set` | `RbTorchAI::Native::DropoutDescriptor#set` | Wewnętrzne cuDNN |
| `at::native::DropoutDescriptor::set_no_dropout` | `RbTorchAI::Native::DropoutDescriptor#set_no_dropout` | Wewnętrzne cuDNN |
| `at::native::FilterDescriptor::print` | `RbTorchAI::Native::FilterDescriptor#print` | Wewnętrzne cuDNN |
| `at::native::FilterDescriptor::set` | `RbTorchAI::Native::FilterDescriptor#set` | Wewnętrzne cuDNN |
| `at::native::RNNDataDescriptor::set` | `RbTorchAI::Native::RNNDataDescriptor#set` | Wewnętrzne cuDNN |
| `at::native::SpatialTransformerDescriptor::set` | `RbTorchAI::Native::SpatialTransformerDescriptor#set` | Wewnętrzne cuDNN |
| `at::native::TensorDescriptor::TensorDescriptor` | `RbTorchAI::Native::TensorDescriptor.new` | Wewnętrzne cuDNN |
| `at::native::TensorDescriptor::print` | `RbTorchAI::Native::TensorDescriptor#print` | Wewnętrzne cuDNN |
| `at::native::TensorDescriptor::set` | `RbTorchAI::Native::TensorDescriptor#set` | Wewnętrzne cuDNN |
| `c10::ArrayRef::ArrayRef` | `RbTorchAI::C10::ArrayRef.new` | CPU |
| `c10::ArrayRef::at` | `RbTorchAI::C10::ArrayRef#at` | CPU |
| `c10::ArrayRef::back` | `RbTorchAI::C10::ArrayRef#back` | CPU |
| `c10::ArrayRef::front` | `RbTorchAI::C10::ArrayRef#front` | CPU |
| `c10::ArrayRef::operator=` | `RbTorchAI::C10::ArrayRef#assign` | CPU |
| `c10::ArrayRef::slice` | `RbTorchAI::C10::ArrayRef#slice` | CPU |
| `c10::Device::Device` | `RbTorchAI::C10::Device.new` | CPU |
| `c10::Device::has_index` | `RbTorchAI::C10::Device#has_index` | CPU |
| `c10::Device::index` | `RbTorchAI::C10::Device#index` | CPU |
| `c10::Device::is_cpu` | `RbTorchAI::C10::Device#is_cpu` | CPU |
| `c10::Device::is_hip` | `RbTorchAI::C10::Device#is_hip` | CPU |
| `c10::Device::is_hpu` | `RbTorchAI::C10::Device#is_hpu` | CPU |
| `c10::Device::is_ipu` | `RbTorchAI::C10::Device#is_ipu` | CPU |
| `c10::Device::is_lazy` | `RbTorchAI::C10::Device#is_lazy` | CPU |
| `c10::Device::is_maia` | `RbTorchAI::C10::Device#is_maia` | CPU |
| `c10::Device::is_meta` | `RbTorchAI::C10::Device#is_meta` | CPU |
| `c10::Device::is_metal` | `RbTorchAI::C10::Device#is_metal` | CPU |
| `c10::Device::is_mps` | `RbTorchAI::C10::Device#is_mps` | CPU |
| `c10::Device::is_mtia` | `RbTorchAI::C10::Device#is_mtia` | CPU |
| `c10::Device::is_privateuseone` | `RbTorchAI::C10::Device#is_privateuseone` | CPU |
| `c10::Device::is_ve` | `RbTorchAI::C10::Device#is_ve` | CPU |
| `c10::Device::is_vulkan` | `RbTorchAI::C10::Device#is_vulkan` | CPU |
| `c10::Device::is_xla` | `RbTorchAI::C10::Device#is_xla` | CPU |
| `c10::Device::operator!=` | `RbTorchAI::C10::Device#!=` | CPU |
| `c10::Device::operator==` | `RbTorchAI::C10::Device#==` | CPU |
| `c10::Device::set_index` | `RbTorchAI::C10::Device#set_index` | CPU |
| `c10::Device::str` | `RbTorchAI::C10::Device#str` | CPU |
| `c10::Device::supports_as_strided` | `RbTorchAI::C10::Device#supports_as_strided` | CPU |
| `c10::Device::type` | `RbTorchAI::C10::Device#type` | CPU |
| `c10::DeviceGuard::DeviceGuard` | `RbTorchAI::C10::DeviceGuard.new` | CPU |
| `c10::DeviceGuard::current_device` | `RbTorchAI::C10::DeviceGuard#current_device` | CPU |
| `c10::DeviceGuard::operator=` | `RbTorchAI::C10::DeviceGuard#assign` | Usunięte w C++ |
| `c10::DeviceGuard::original_device` | `RbTorchAI::C10::DeviceGuard#original_device` | CPU |
| `c10::DeviceGuard::reset_device` | `RbTorchAI::C10::DeviceGuard#reset_device` | CPU |
| `c10::DeviceGuard::set_index` | `RbTorchAI::C10::DeviceGuard#set_index` | CPU |
| `c10::DeviceGuard::~DeviceGuard` | `RbTorchAI::C10::DeviceGuard#close` | CPU |
| `c10::Half::Half` | `RbTorchAI::C10::Half.new` | CPU |
| `c10::Half::operator float` | `RbTorchAI::C10::Half#to_float` | CPU |
| `c10::OptionalArrayRef::OptionalArrayRef` | `RbTorchAI::C10::OptionalArrayRef.new` | CPU |
| `c10::OptionalArrayRef::emplace` | `RbTorchAI::C10::OptionalArrayRef#emplace` | CPU |
| `c10::OptionalArrayRef::has_value` | `RbTorchAI::C10::OptionalArrayRef#has_value` | CPU |
| `c10::OptionalArrayRef::operator bool` | `RbTorchAI::C10::OptionalArrayRef#to_bool` | CPU |
| `c10::OptionalArrayRef::operator*` | `RbTorchAI::C10::OptionalArrayRef#deref` | CPU |
| `c10::OptionalArrayRef::operator->` | `RbTorchAI::C10::OptionalArrayRef#get` | CPU |
| `c10::OptionalArrayRef::operator=` | `RbTorchAI::C10::OptionalArrayRef#assign` | CPU |
| `c10::OptionalArrayRef::operator==` | `RbTorchAI::C10::OptionalArrayRef#==` | CPU |
| `c10::OptionalArrayRef::reset` | `RbTorchAI::C10::OptionalArrayRef#reset` | CPU |
| `c10::OptionalArrayRef::swap` | `RbTorchAI::C10::OptionalArrayRef#swap` | CPU |
| `c10::OptionalArrayRef::value` | `RbTorchAI::C10::OptionalArrayRef#value` | CPU |
| `c10::OptionalArrayRef::value_or` | `RbTorchAI::C10::OptionalArrayRef#value_or` | CPU |
| `c10::OptionalArrayRef::~OptionalArrayRef` | `RbTorchAI::C10::OptionalArrayRef#close` | CPU |
| `c10::OptionalDeviceGuard::OptionalDeviceGuard` | `RbTorchAI::C10::OptionalDeviceGuard.new` | CPU |
| `c10::OptionalDeviceGuard::current_device` | `RbTorchAI::C10::OptionalDeviceGuard#current_device` | CPU |
| `c10::OptionalDeviceGuard::operator=` | `RbTorchAI::C10::OptionalDeviceGuard#assign` | Usunięte w C++ |
| `c10::OptionalDeviceGuard::original_device` | `RbTorchAI::C10::OptionalDeviceGuard#original_device` | CPU |
| `c10::OptionalDeviceGuard::reset_device` | `RbTorchAI::C10::OptionalDeviceGuard#reset_device` | CPU |
| `c10::OptionalDeviceGuard::~OptionalDeviceGuard` | `RbTorchAI::C10::OptionalDeviceGuard#close` | CPU |
| `c10::cuda::CUDAGuard::CUDAGuard` | `RbTorchAI::C10::Cuda::CUDAGuard.new` | CUDA |
| `c10::cuda::CUDAGuard::current_device` | `RbTorchAI::C10::Cuda::CUDAGuard#current_device` | CUDA |
| `c10::cuda::CUDAGuard::operator=` | `RbTorchAI::C10::Cuda::CUDAGuard#assign` | Usunięte w C++ |
| `c10::cuda::CUDAGuard::original_device` | `RbTorchAI::C10::Cuda::CUDAGuard#original_device` | CUDA |
| `c10::cuda::CUDAGuard::reset_device` | `RbTorchAI::C10::Cuda::CUDAGuard#reset_device` | CUDA |
| `c10::cuda::CUDAGuard::set_device` | `RbTorchAI::C10::Cuda::CUDAGuard#set_device` | CUDA |
| `c10::cuda::CUDAGuard::set_index` | `RbTorchAI::C10::Cuda::CUDAGuard#set_index` | CUDA |
| `c10::cuda::CUDAGuard::~CUDAGuard` | `RbTorchAI::C10::Cuda::CUDAGuard#close` | CUDA |
| `c10::cuda::CUDAMultiStreamGuard::CUDAMultiStreamGuard` | `RbTorchAI::C10::Cuda::CUDAMultiStreamGuard.new` | CUDA |
| `c10::cuda::CUDAMultiStreamGuard::operator=` | `RbTorchAI::C10::Cuda::CUDAMultiStreamGuard#assign` | Usunięte w C++ |
| `c10::cuda::CUDAMultiStreamGuard::~CUDAMultiStreamGuard` | `RbTorchAI::C10::Cuda::CUDAMultiStreamGuard#close` | CUDA |
| `c10::cuda::CUDAStreamGuard::CUDAStreamGuard` | `RbTorchAI::C10::Cuda::CUDAStreamGuard.new` | CUDA |
| `c10::cuda::CUDAStreamGuard::current_device` | `RbTorchAI::C10::Cuda::CUDAStreamGuard#current_device` | CUDA |
| `c10::cuda::CUDAStreamGuard::current_stream` | `RbTorchAI::C10::Cuda::CUDAStreamGuard#current_stream` | CUDA |
| `c10::cuda::CUDAStreamGuard::operator=` | `RbTorchAI::C10::Cuda::CUDAStreamGuard#assign` | Usunięte w C++ |
| `c10::cuda::CUDAStreamGuard::original_device` | `RbTorchAI::C10::Cuda::CUDAStreamGuard#original_device` | CUDA |
| `c10::cuda::CUDAStreamGuard::original_stream` | `RbTorchAI::C10::Cuda::CUDAStreamGuard#original_stream` | CUDA |
| `c10::cuda::CUDAStreamGuard::reset_stream` | `RbTorchAI::C10::Cuda::CUDAStreamGuard#reset_stream` | CUDA |
| `c10::cuda::CUDAStreamGuard::~CUDAStreamGuard` | `RbTorchAI::C10::Cuda::CUDAStreamGuard#close` | CUDA |
| `c10::cuda::OptionalCUDAGuard::OptionalCUDAGuard` | `RbTorchAI::C10::Cuda::OptionalCUDAGuard.new` | CUDA |
| `c10::cuda::OptionalCUDAGuard::current_device` | `RbTorchAI::C10::Cuda::OptionalCUDAGuard#current_device` | CUDA |
| `c10::cuda::OptionalCUDAGuard::operator=` | `RbTorchAI::C10::Cuda::OptionalCUDAGuard#assign` | Usunięte w C++ |
| `c10::cuda::OptionalCUDAGuard::original_device` | `RbTorchAI::C10::Cuda::OptionalCUDAGuard#original_device` | CUDA |
| `c10::cuda::OptionalCUDAGuard::reset` | `RbTorchAI::C10::Cuda::OptionalCUDAGuard#reset` | CUDA |
| `c10::cuda::OptionalCUDAGuard::reset_device` | `RbTorchAI::C10::Cuda::OptionalCUDAGuard#reset_device` | CUDA |
| `c10::cuda::OptionalCUDAGuard::set_device` | `RbTorchAI::C10::Cuda::OptionalCUDAGuard#set_device` | CUDA |
| `c10::cuda::OptionalCUDAGuard::set_index` | `RbTorchAI::C10::Cuda::OptionalCUDAGuard#set_index` | CUDA |
| `c10::cuda::OptionalCUDAGuard::~OptionalCUDAGuard` | `RbTorchAI::C10::Cuda::OptionalCUDAGuard#close` | CUDA |
| `c10::cuda::OptionalCUDAStreamGuard::OptionalCUDAStreamGuard` | `RbTorchAI::C10::Cuda::OptionalCUDAStreamGuard.new` | CUDA |
| `c10::cuda::OptionalCUDAStreamGuard::current_stream` | `RbTorchAI::C10::Cuda::OptionalCUDAStreamGuard#current_stream` | CUDA |
| `c10::cuda::OptionalCUDAStreamGuard::operator=` | `RbTorchAI::C10::Cuda::OptionalCUDAStreamGuard#assign` | Usunięte w C++ |
| `c10::cuda::OptionalCUDAStreamGuard::original_stream` | `RbTorchAI::C10::Cuda::OptionalCUDAStreamGuard#original_stream` | CUDA |
| `c10::cuda::OptionalCUDAStreamGuard::reset` | `RbTorchAI::C10::Cuda::OptionalCUDAStreamGuard#reset` | CUDA |
| `c10::cuda::OptionalCUDAStreamGuard::reset_stream` | `RbTorchAI::C10::Cuda::OptionalCUDAStreamGuard#reset_stream` | CUDA |
| `c10::cuda::OptionalCUDAStreamGuard::~OptionalCUDAStreamGuard` | `RbTorchAI::C10::Cuda::OptionalCUDAStreamGuard#close` | CUDA |
| `c10::optional::has_value` | `RbTorchAI::C10::Optional.has_value` | CPU |
| `c10::optional::value` | `RbTorchAI::C10::Optional.value` | CPU |
| `c10::optional::value_or` | `RbTorchAI::C10::Optional.value_or` | CPU |
| `torch::InferenceMode::InferenceMode` | `RbTorchAI::InferenceMode.new` | CPU |
| `torch::NoGradGuard::NoGradGuard` | `RbTorchAI::NoGradGuard.new` | CPU |
| `torch::NoGradGuard::~NoGradGuard` | `RbTorchAI::NoGradGuard#close` | CPU |
| `torch::autograd::AutogradContext::AutogradContext` | `RbTorchAI::Autograd::AutogradContext.new` | CPU |
| `torch::autograd::AutogradContext::get_and_bump_dirty` | `RbTorchAI::Autograd::AutogradContext#get_and_bump_dirty` | CPU |
| `torch::autograd::AutogradContext::get_non_differentiable` | `RbTorchAI::Autograd::AutogradContext#get_non_differentiable` | CPU |
| `torch::autograd::AutogradContext::get_saved_variables` | `RbTorchAI::Autograd::AutogradContext#get_saved_variables` | CPU |
| `torch::autograd::AutogradContext::mark_dirty` | `RbTorchAI::Autograd::AutogradContext#mark_dirty` | CPU |
| `torch::autograd::AutogradContext::mark_non_differentiable` | `RbTorchAI::Autograd::AutogradContext#mark_non_differentiable` | CPU |
| `torch::autograd::AutogradContext::needs_input_grad` | `RbTorchAI::Autograd::AutogradContext#needs_input_grad` | CPU |
| `torch::autograd::AutogradContext::operator=` | `RbTorchAI::Autograd::AutogradContext#assign` | Usunięte w C++ |
| `torch::autograd::AutogradContext::save_for_backward` | `RbTorchAI::Autograd::AutogradContext#save_for_backward` | CPU |
| `torch::autograd::AutogradContext::set_materialize_grads` | `RbTorchAI::Autograd::AutogradContext#set_materialize_grads` | CPU |
| `torch::autograd::AutogradContext::~AutogradContext` | `RbTorchAI::Autograd::AutogradContext#close` | CPU |
| `torch::autograd::Function::apply` | `RbTorchAI::Autograd::Function.apply` | CPU |
| `torch::autograd::backward` | `RbTorchAI::Autograd.backward` | CPU |
| `torch::autograd::grad` | `RbTorchAI::Autograd.grad` | CPU |
| `torch::stable::InferenceMode::InferenceMode` | `RbTorchAI::Stable::InferenceMode.new` | Adapter c10 |
| `torch::stable::InferenceMode::is_enabled` | `RbTorchAI::Stable::InferenceMode.is_enabled` | Adapter c10 |
| `torch::stable::InferenceMode::operator=` | `RbTorchAI::Stable::InferenceMode#assign` | Usunięte w c10 |
| `torch::stable::InferenceMode::~InferenceMode` | `RbTorchAI::Stable::InferenceMode#close` | Adapter c10 |
| `torch::stable::accelerator::DeviceGuard::DeviceGuard` | `RbTorchAI::Stable::Accelerator::DeviceGuard.new` | Adapter c10 |
| `torch::stable::accelerator::DeviceGuard::set_index` | `RbTorchAI::Stable::Accelerator::DeviceGuard#set_index` | Adapter c10 |

## 0.5 — Funkcje sieci neuronowych (0.5.0)

100 funkcji modułu RbTorchAI::Nn::Functional wywołuje publiczne funkcje LibTorch 2.8.0.
Generator odczytuje nagłówki frontendu C++ i tworzy kod wywołań oraz
[sygnatury Ruby](lib/rbtorch_ai/functional.rb). Testy obejmują operacje na CPU,
propagację wsteczną, bufory wyjściowe, indeksy i obsługę błędów.
Etapy 1.4 i 1.9 obejmują pełną weryfikację przeciążeń i akceleratorów.

| PyTorch C++ | Ruby |
|---|---|
| `torch::nn::functional::adaptive_avg_pool1d` | `RbTorchAI::Nn::Functional.adaptive_avg_pool1d` |
| `torch::nn::functional::adaptive_avg_pool2d` | `RbTorchAI::Nn::Functional.adaptive_avg_pool2d` |
| `torch::nn::functional::adaptive_avg_pool3d` | `RbTorchAI::Nn::Functional.adaptive_avg_pool3d` |
| `torch::nn::functional::adaptive_max_pool1d` | `RbTorchAI::Nn::Functional.adaptive_max_pool1d` |
| `torch::nn::functional::adaptive_max_pool2d` | `RbTorchAI::Nn::Functional.adaptive_max_pool2d` |
| `torch::nn::functional::adaptive_max_pool3d` | `RbTorchAI::Nn::Functional.adaptive_max_pool3d` |
| `torch::nn::functional::affine_grid` | `RbTorchAI::Nn::Functional.affine_grid` |
| `torch::nn::functional::alpha_dropout` | `RbTorchAI::Nn::Functional.alpha_dropout` |
| `torch::nn::functional::avg_pool1d` | `RbTorchAI::Nn::Functional.avg_pool1d` |
| `torch::nn::functional::avg_pool2d` | `RbTorchAI::Nn::Functional.avg_pool2d` |
| `torch::nn::functional::avg_pool3d` | `RbTorchAI::Nn::Functional.avg_pool3d` |
| `torch::nn::functional::batch_norm` | `RbTorchAI::Nn::Functional.batch_norm` |
| `torch::nn::functional::bilinear` | `RbTorchAI::Nn::Functional.bilinear` |
| `torch::nn::functional::binary_cross_entropy` | `RbTorchAI::Nn::Functional.binary_cross_entropy` |
| `torch::nn::functional::binary_cross_entropy_with_logits` | `RbTorchAI::Nn::Functional.binary_cross_entropy_with_logits` |
| `torch::nn::functional::celu` | `RbTorchAI::Nn::Functional.celu` |
| `torch::nn::functional::conv1d` | `RbTorchAI::Nn::Functional.conv1d` |
| `torch::nn::functional::conv2d` | `RbTorchAI::Nn::Functional.conv2d` |
| `torch::nn::functional::conv3d` | `RbTorchAI::Nn::Functional.conv3d` |
| `torch::nn::functional::conv_transpose1d` | `RbTorchAI::Nn::Functional.conv_transpose1d` |
| `torch::nn::functional::conv_transpose2d` | `RbTorchAI::Nn::Functional.conv_transpose2d` |
| `torch::nn::functional::conv_transpose3d` | `RbTorchAI::Nn::Functional.conv_transpose3d` |
| `torch::nn::functional::cosine_embedding_loss` | `RbTorchAI::Nn::Functional.cosine_embedding_loss` |
| `torch::nn::functional::cosine_similarity` | `RbTorchAI::Nn::Functional.cosine_similarity` |
| `torch::nn::functional::cross_entropy` | `RbTorchAI::Nn::Functional.cross_entropy` |
| `torch::nn::functional::ctc_loss` | `RbTorchAI::Nn::Functional.ctc_loss` |
| `torch::nn::functional::dropout` | `RbTorchAI::Nn::Functional.dropout` |
| `torch::nn::functional::dropout2d` | `RbTorchAI::Nn::Functional.dropout2d` |
| `torch::nn::functional::dropout3d` | `RbTorchAI::Nn::Functional.dropout3d` |
| `torch::nn::functional::elu` | `RbTorchAI::Nn::Functional.elu` |
| `torch::nn::functional::embedding` | `RbTorchAI::Nn::Functional.embedding` |
| `torch::nn::functional::embedding_bag` | `RbTorchAI::Nn::Functional.embedding_bag` |
| `torch::nn::functional::feature_alpha_dropout` | `RbTorchAI::Nn::Functional.feature_alpha_dropout` |
| `torch::nn::functional::fold` | `RbTorchAI::Nn::Functional.fold` |
| `torch::nn::functional::fractional_max_pool2d` | `RbTorchAI::Nn::Functional.fractional_max_pool2d` |
| `torch::nn::functional::fractional_max_pool3d` | `RbTorchAI::Nn::Functional.fractional_max_pool3d` |
| `torch::nn::functional::gelu` | `RbTorchAI::Nn::Functional.gelu` |
| `torch::nn::functional::glu` | `RbTorchAI::Nn::Functional.glu` |
| `torch::nn::functional::grid_sample` | `RbTorchAI::Nn::Functional.grid_sample` |
| `torch::nn::functional::group_norm` | `RbTorchAI::Nn::Functional.group_norm` |
| `torch::nn::functional::gumbel_softmax` | `RbTorchAI::Nn::Functional.gumbel_softmax` |
| `torch::nn::functional::hardshrink` | `RbTorchAI::Nn::Functional.hardshrink` |
| `torch::nn::functional::hardtanh` | `RbTorchAI::Nn::Functional.hardtanh` |
| `torch::nn::functional::hinge_embedding_loss` | `RbTorchAI::Nn::Functional.hinge_embedding_loss` |
| `torch::nn::functional::huber_loss` | `RbTorchAI::Nn::Functional.huber_loss` |
| `torch::nn::functional::instance_norm` | `RbTorchAI::Nn::Functional.instance_norm` |
| `torch::nn::functional::interpolate` | `RbTorchAI::Nn::Functional.interpolate` |
| `torch::nn::functional::kl_div` | `RbTorchAI::Nn::Functional.kl_div` |
| `torch::nn::functional::l1_loss` | `RbTorchAI::Nn::Functional.l1_loss` |
| `torch::nn::functional::layer_norm` | `RbTorchAI::Nn::Functional.layer_norm` |
| `torch::nn::functional::leaky_relu` | `RbTorchAI::Nn::Functional.leaky_relu` |
| `torch::nn::functional::linear` | `RbTorchAI::Nn::Functional.linear` |
| `torch::nn::functional::local_response_norm` | `RbTorchAI::Nn::Functional.local_response_norm` |
| `torch::nn::functional::log_softmax` | `RbTorchAI::Nn::Functional.log_softmax` |
| `torch::nn::functional::logsigmoid` | `RbTorchAI::Nn::Functional.logsigmoid` |
| `torch::nn::functional::lp_pool1d` | `RbTorchAI::Nn::Functional.lp_pool1d` |
| `torch::nn::functional::lp_pool2d` | `RbTorchAI::Nn::Functional.lp_pool2d` |
| `torch::nn::functional::lp_pool3d` | `RbTorchAI::Nn::Functional.lp_pool3d` |
| `torch::nn::functional::margin_ranking_loss` | `RbTorchAI::Nn::Functional.margin_ranking_loss` |
| `torch::nn::functional::max_pool1d` | `RbTorchAI::Nn::Functional.max_pool1d` |
| `torch::nn::functional::max_pool1d_with_indices` | `RbTorchAI::Nn::Functional.max_pool1d_with_indices` |
| `torch::nn::functional::max_pool2d` | `RbTorchAI::Nn::Functional.max_pool2d` |
| `torch::nn::functional::max_pool2d_with_indices` | `RbTorchAI::Nn::Functional.max_pool2d_with_indices` |
| `torch::nn::functional::max_pool3d` | `RbTorchAI::Nn::Functional.max_pool3d` |
| `torch::nn::functional::max_pool3d_with_indices` | `RbTorchAI::Nn::Functional.max_pool3d_with_indices` |
| `torch::nn::functional::max_unpool1d` | `RbTorchAI::Nn::Functional.max_unpool1d` |
| `torch::nn::functional::max_unpool2d` | `RbTorchAI::Nn::Functional.max_unpool2d` |
| `torch::nn::functional::max_unpool3d` | `RbTorchAI::Nn::Functional.max_unpool3d` |
| `torch::nn::functional::mish` | `RbTorchAI::Nn::Functional.mish` |
| `torch::nn::functional::mse_loss` | `RbTorchAI::Nn::Functional.mse_loss` |
| `torch::nn::functional::multi_margin_loss` | `RbTorchAI::Nn::Functional.multi_margin_loss` |
| `torch::nn::functional::multilabel_margin_loss` | `RbTorchAI::Nn::Functional.multilabel_margin_loss` |
| `torch::nn::functional::multilabel_soft_margin_loss` | `RbTorchAI::Nn::Functional.multilabel_soft_margin_loss` |
| `torch::nn::functional::nll_loss` | `RbTorchAI::Nn::Functional.nll_loss` |
| `torch::nn::functional::normalize` | `RbTorchAI::Nn::Functional.normalize` |
| `torch::nn::functional::one_hot` | `RbTorchAI::Nn::Functional.one_hot` |
| `torch::nn::functional::pad` | `RbTorchAI::Nn::Functional.pad` |
| `torch::nn::functional::pairwise_distance` | `RbTorchAI::Nn::Functional.pairwise_distance` |
| `torch::nn::functional::pdist` | `RbTorchAI::Nn::Functional.pdist` |
| `torch::nn::functional::pixel_shuffle` | `RbTorchAI::Nn::Functional.pixel_shuffle` |
| `torch::nn::functional::pixel_unshuffle` | `RbTorchAI::Nn::Functional.pixel_unshuffle` |
| `torch::nn::functional::poisson_nll_loss` | `RbTorchAI::Nn::Functional.poisson_nll_loss` |
| `torch::nn::functional::prelu` | `RbTorchAI::Nn::Functional.prelu` |
| `torch::nn::functional::relu` | `RbTorchAI::Nn::Functional.relu` |
| `torch::nn::functional::relu6` | `RbTorchAI::Nn::Functional.relu6` |
| `torch::nn::functional::rrelu` | `RbTorchAI::Nn::Functional.rrelu` |
| `torch::nn::functional::selu` | `RbTorchAI::Nn::Functional.selu` |
| `torch::nn::functional::silu` | `RbTorchAI::Nn::Functional.silu` |
| `torch::nn::functional::smooth_l1_loss` | `RbTorchAI::Nn::Functional.smooth_l1_loss` |
| `torch::nn::functional::soft_margin_loss` | `RbTorchAI::Nn::Functional.soft_margin_loss` |
| `torch::nn::functional::softmax` | `RbTorchAI::Nn::Functional.softmax` |
| `torch::nn::functional::softmin` | `RbTorchAI::Nn::Functional.softmin` |
| `torch::nn::functional::softplus` | `RbTorchAI::Nn::Functional.softplus` |
| `torch::nn::functional::softshrink` | `RbTorchAI::Nn::Functional.softshrink` |
| `torch::nn::functional::softsign` | `RbTorchAI::Nn::Functional.softsign` |
| `torch::nn::functional::tanhshrink` | `RbTorchAI::Nn::Functional.tanhshrink` |
| `torch::nn::functional::threshold` | `RbTorchAI::Nn::Functional.threshold` |
| `torch::nn::functional::triplet_margin_loss` | `RbTorchAI::Nn::Functional.triplet_margin_loss` |
| `torch::nn::functional::triplet_margin_with_distance_loss` | `RbTorchAI::Nn::Functional.triplet_margin_with_distance_loss` |
| `torch::nn::functional::unfold` | `RbTorchAI::Nn::Functional.unfold` |

## 0.6 — Moduły NN i opcje (0.6.0)

424 mapowania nazw. Test dostępności metod nie mierzy pokrycia przeciążeń. [Zakres i ograniczenia](README.md#moduły-sieci-neuronowych-w-060).

| PyTorch C++ | Ruby |
|---|---|
| `torch::nn::AdaptiveAvgPool1dImpl::forward` | `RbTorchAI::Nn::AdaptiveAvgPool1dImpl#forward` |
| `torch::nn::AdaptiveAvgPool2dImpl::forward` | `RbTorchAI::Nn::AdaptiveAvgPool2dImpl#forward` |
| `torch::nn::AdaptiveAvgPool3dImpl::forward` | `RbTorchAI::Nn::AdaptiveAvgPool3dImpl#forward` |
| `torch::nn::AdaptiveMaxPool1dImpl::forward` | `RbTorchAI::Nn::AdaptiveMaxPool1dImpl#forward` |
| `torch::nn::AdaptiveMaxPool1dImpl::forward_with_indices` | `RbTorchAI::Nn::AdaptiveMaxPool1dImpl#forward_with_indices` |
| `torch::nn::AdaptiveMaxPool2dImpl::forward` | `RbTorchAI::Nn::AdaptiveMaxPool2dImpl#forward` |
| `torch::nn::AdaptiveMaxPool2dImpl::forward_with_indices` | `RbTorchAI::Nn::AdaptiveMaxPool2dImpl#forward_with_indices` |
| `torch::nn::AdaptiveMaxPool3dImpl::forward` | `RbTorchAI::Nn::AdaptiveMaxPool3dImpl#forward` |
| `torch::nn::AdaptiveMaxPool3dImpl::forward_with_indices` | `RbTorchAI::Nn::AdaptiveMaxPool3dImpl#forward_with_indices` |
| `torch::nn::AlphaDropoutImpl::forward` | `RbTorchAI::Nn::AlphaDropoutImpl#forward` |
| `torch::nn::AlphaDropoutImpl::pretty_print` | `RbTorchAI::Nn::AlphaDropoutImpl#pretty_print` |
| `torch::nn::AnyModule::AnyModule` | `RbTorchAI::Nn::AnyModule.new` |
| `torch::nn::AnyModule::any_forward` | `RbTorchAI::Nn::AnyModule#any_forward` |
| `torch::nn::AnyModule::clone` | `RbTorchAI::Nn::AnyModule#clone` |
| `torch::nn::AnyModule::forward` | `RbTorchAI::Nn::AnyModule#forward` |
| `torch::nn::AnyModule::get` | `RbTorchAI::Nn::AnyModule#get` |
| `torch::nn::AnyModule::is_empty` | `RbTorchAI::Nn::AnyModule#is_empty` |
| `torch::nn::AnyModule::operator=` | `RbTorchAI::Nn::AnyModule#assign` |
| `torch::nn::AnyModule::ptr` | `RbTorchAI::Nn::AnyModule#ptr` |
| `torch::nn::AnyModule::type_info` | `RbTorchAI::Nn::AnyModule#type_info` |
| `torch::nn::AvgPool1dImpl::forward` | `RbTorchAI::Nn::AvgPool1dImpl#forward` |
| `torch::nn::AvgPool2dImpl::forward` | `RbTorchAI::Nn::AvgPool2dImpl#forward` |
| `torch::nn::AvgPool3dImpl::forward` | `RbTorchAI::Nn::AvgPool3dImpl#forward` |
| `torch::nn::BCELossImpl::BCELossImpl` | `RbTorchAI::Nn::BCELossImpl.new` |
| `torch::nn::BCELossImpl::forward` | `RbTorchAI::Nn::BCELossImpl#forward` |
| `torch::nn::BCELossImpl::pretty_print` | `RbTorchAI::Nn::BCELossImpl#pretty_print` |
| `torch::nn::BCELossImpl::reset` | `RbTorchAI::Nn::BCELossImpl#reset` |
| `torch::nn::BCEWithLogitsLossImpl::BCEWithLogitsLossImpl` | `RbTorchAI::Nn::BCEWithLogitsLossImpl.new` |
| `torch::nn::BCEWithLogitsLossImpl::forward` | `RbTorchAI::Nn::BCEWithLogitsLossImpl#forward` |
| `torch::nn::BCEWithLogitsLossImpl::pretty_print` | `RbTorchAI::Nn::BCEWithLogitsLossImpl#pretty_print` |
| `torch::nn::BCEWithLogitsLossImpl::reset` | `RbTorchAI::Nn::BCEWithLogitsLossImpl#reset` |
| `torch::nn::BilinearImpl::BilinearImpl` | `RbTorchAI::Nn::BilinearImpl.new` |
| `torch::nn::BilinearImpl::forward` | `RbTorchAI::Nn::BilinearImpl#forward` |
| `torch::nn::BilinearImpl::pretty_print` | `RbTorchAI::Nn::BilinearImpl#pretty_print` |
| `torch::nn::BilinearImpl::reset` | `RbTorchAI::Nn::BilinearImpl#reset` |
| `torch::nn::BilinearImpl::reset_parameters` | `RbTorchAI::Nn::BilinearImpl#reset_parameters` |
| `torch::nn::CELUImpl::CELUImpl` | `RbTorchAI::Nn::CELUImpl.new` |
| `torch::nn::CELUImpl::forward` | `RbTorchAI::Nn::CELUImpl#forward` |
| `torch::nn::CELUImpl::pretty_print` | `RbTorchAI::Nn::CELUImpl#pretty_print` |
| `torch::nn::CELUImpl::reset` | `RbTorchAI::Nn::CELUImpl#reset` |
| `torch::nn::CTCLossImpl::CTCLossImpl` | `RbTorchAI::Nn::CTCLossImpl.new` |
| `torch::nn::CTCLossImpl::forward` | `RbTorchAI::Nn::CTCLossImpl#forward` |
| `torch::nn::CTCLossImpl::pretty_print` | `RbTorchAI::Nn::CTCLossImpl#pretty_print` |
| `torch::nn::CTCLossImpl::reset` | `RbTorchAI::Nn::CTCLossImpl#reset` |
| `torch::nn::Cloneable::Module` | `RbTorchAI::Nn::Module.new` |
| `torch::nn::Cloneable::clone` | `RbTorchAI::Nn::Cloneable#clone` |
| `torch::nn::Cloneable::reset` | `RbTorchAI::Nn::Cloneable#reset` |
| `torch::nn::Conv1dImpl::Conv1dImpl` | `RbTorchAI::Nn::Conv1dImpl.new` |
| `torch::nn::Conv1dImpl::forward` | `RbTorchAI::Nn::Conv1dImpl#forward` |
| `torch::nn::Conv2dImpl::Conv2dImpl` | `RbTorchAI::Nn::Conv2dImpl.new` |
| `torch::nn::Conv2dImpl::forward` | `RbTorchAI::Nn::Conv2dImpl#forward` |
| `torch::nn::Conv3dImpl::Conv3dImpl` | `RbTorchAI::Nn::Conv3dImpl.new` |
| `torch::nn::Conv3dImpl::forward` | `RbTorchAI::Nn::Conv3dImpl#forward` |
| `torch::nn::ConvTranspose1dImpl::ConvTranspose1dImpl` | `RbTorchAI::Nn::ConvTranspose1dImpl.new` |
| `torch::nn::ConvTranspose1dImpl::forward` | `RbTorchAI::Nn::ConvTranspose1dImpl#forward` |
| `torch::nn::ConvTranspose2dImpl::ConvTranspose2dImpl` | `RbTorchAI::Nn::ConvTranspose2dImpl.new` |
| `torch::nn::ConvTranspose2dImpl::forward` | `RbTorchAI::Nn::ConvTranspose2dImpl#forward` |
| `torch::nn::ConvTranspose3dImpl::ConvTranspose3dImpl` | `RbTorchAI::Nn::ConvTranspose3dImpl.new` |
| `torch::nn::ConvTranspose3dImpl::forward` | `RbTorchAI::Nn::ConvTranspose3dImpl#forward` |
| `torch::nn::CosineEmbeddingLossImpl::CosineEmbeddingLossImpl` | `RbTorchAI::Nn::CosineEmbeddingLossImpl.new` |
| `torch::nn::CosineEmbeddingLossImpl::forward` | `RbTorchAI::Nn::CosineEmbeddingLossImpl#forward` |
| `torch::nn::CosineEmbeddingLossImpl::pretty_print` | `RbTorchAI::Nn::CosineEmbeddingLossImpl#pretty_print` |
| `torch::nn::CosineEmbeddingLossImpl::reset` | `RbTorchAI::Nn::CosineEmbeddingLossImpl#reset` |
| `torch::nn::CrossEntropyLossImpl::CrossEntropyLossImpl` | `RbTorchAI::Nn::CrossEntropyLossImpl.new` |
| `torch::nn::CrossEntropyLossImpl::forward` | `RbTorchAI::Nn::CrossEntropyLossImpl#forward` |
| `torch::nn::CrossEntropyLossImpl::pretty_print` | `RbTorchAI::Nn::CrossEntropyLossImpl#pretty_print` |
| `torch::nn::CrossEntropyLossImpl::reset` | `RbTorchAI::Nn::CrossEntropyLossImpl#reset` |
| `torch::nn::Dropout2dImpl::forward` | `RbTorchAI::Nn::Dropout2dImpl#forward` |
| `torch::nn::Dropout2dImpl::pretty_print` | `RbTorchAI::Nn::Dropout2dImpl#pretty_print` |
| `torch::nn::Dropout3dImpl::forward` | `RbTorchAI::Nn::Dropout3dImpl#forward` |
| `torch::nn::Dropout3dImpl::pretty_print` | `RbTorchAI::Nn::Dropout3dImpl#pretty_print` |
| `torch::nn::DropoutImpl::forward` | `RbTorchAI::Nn::DropoutImpl#forward` |
| `torch::nn::DropoutImpl::pretty_print` | `RbTorchAI::Nn::DropoutImpl#pretty_print` |
| `torch::nn::ELUImpl::ELUImpl` | `RbTorchAI::Nn::ELUImpl.new` |
| `torch::nn::ELUImpl::forward` | `RbTorchAI::Nn::ELUImpl#forward` |
| `torch::nn::ELUImpl::pretty_print` | `RbTorchAI::Nn::ELUImpl#pretty_print` |
| `torch::nn::ELUImpl::reset` | `RbTorchAI::Nn::ELUImpl#reset` |
| `torch::nn::Embedding::from_pretrained` | `RbTorchAI::Nn::Embedding.from_pretrained` |
| `torch::nn::EmbeddingBag::from_pretrained` | `RbTorchAI::Nn::EmbeddingBag.from_pretrained` |
| `torch::nn::EmbeddingBagImpl::EmbeddingBagImpl` | `RbTorchAI::Nn::EmbeddingBagImpl.new` |
| `torch::nn::EmbeddingBagImpl::forward` | `RbTorchAI::Nn::EmbeddingBagImpl#forward` |
| `torch::nn::EmbeddingBagImpl::pretty_print` | `RbTorchAI::Nn::EmbeddingBagImpl#pretty_print` |
| `torch::nn::EmbeddingBagImpl::reset` | `RbTorchAI::Nn::EmbeddingBagImpl#reset` |
| `torch::nn::EmbeddingBagImpl::reset_parameters` | `RbTorchAI::Nn::EmbeddingBagImpl#reset_parameters` |
| `torch::nn::EmbeddingImpl::EmbeddingImpl` | `RbTorchAI::Nn::EmbeddingImpl.new` |
| `torch::nn::EmbeddingImpl::forward` | `RbTorchAI::Nn::EmbeddingImpl#forward` |
| `torch::nn::EmbeddingImpl::pretty_print` | `RbTorchAI::Nn::EmbeddingImpl#pretty_print` |
| `torch::nn::EmbeddingImpl::reset` | `RbTorchAI::Nn::EmbeddingImpl#reset` |
| `torch::nn::EmbeddingImpl::reset_parameters` | `RbTorchAI::Nn::EmbeddingImpl#reset_parameters` |
| `torch::nn::FeatureAlphaDropoutImpl::forward` | `RbTorchAI::Nn::FeatureAlphaDropoutImpl#forward` |
| `torch::nn::FeatureAlphaDropoutImpl::pretty_print` | `RbTorchAI::Nn::FeatureAlphaDropoutImpl#pretty_print` |
| `torch::nn::FlattenImpl::FlattenImpl` | `RbTorchAI::Nn::FlattenImpl.new` |
| `torch::nn::FlattenImpl::forward` | `RbTorchAI::Nn::FlattenImpl#forward` |
| `torch::nn::FlattenImpl::pretty_print` | `RbTorchAI::Nn::FlattenImpl#pretty_print` |
| `torch::nn::FlattenImpl::reset` | `RbTorchAI::Nn::FlattenImpl#reset` |
| `torch::nn::FoldOptions::FoldOptions` | `RbTorchAI::Nn::FoldOptions.new` |
| `torch::nn::FoldOptions::dilation` | `RbTorchAI::Nn::FoldOptions#dilation` |
| `torch::nn::FoldOptions::kernel_size` | `RbTorchAI::Nn::FoldOptions#kernel_size` |
| `torch::nn::FoldOptions::output_size` | `RbTorchAI::Nn::FoldOptions#output_size` |
| `torch::nn::FoldOptions::padding` | `RbTorchAI::Nn::FoldOptions#padding` |
| `torch::nn::FoldOptions::stride` | `RbTorchAI::Nn::FoldOptions#stride` |
| `torch::nn::FractionalMaxPool2dImpl::FractionalMaxPool2dImpl` | `RbTorchAI::Nn::FractionalMaxPool2dImpl.new` |
| `torch::nn::FractionalMaxPool2dImpl::forward` | `RbTorchAI::Nn::FractionalMaxPool2dImpl#forward` |
| `torch::nn::FractionalMaxPool2dImpl::forward_with_indices` | `RbTorchAI::Nn::FractionalMaxPool2dImpl#forward_with_indices` |
| `torch::nn::FractionalMaxPool2dImpl::pretty_print` | `RbTorchAI::Nn::FractionalMaxPool2dImpl#pretty_print` |
| `torch::nn::FractionalMaxPool2dImpl::reset` | `RbTorchAI::Nn::FractionalMaxPool2dImpl#reset` |
| `torch::nn::FractionalMaxPool3dImpl::FractionalMaxPool3dImpl` | `RbTorchAI::Nn::FractionalMaxPool3dImpl.new` |
| `torch::nn::FractionalMaxPool3dImpl::forward` | `RbTorchAI::Nn::FractionalMaxPool3dImpl#forward` |
| `torch::nn::FractionalMaxPool3dImpl::forward_with_indices` | `RbTorchAI::Nn::FractionalMaxPool3dImpl#forward_with_indices` |
| `torch::nn::FractionalMaxPool3dImpl::pretty_print` | `RbTorchAI::Nn::FractionalMaxPool3dImpl#pretty_print` |
| `torch::nn::FractionalMaxPool3dImpl::reset` | `RbTorchAI::Nn::FractionalMaxPool3dImpl#reset` |
| `torch::nn::FunctionalImpl::FunctionalImpl` | `RbTorchAI::Nn::FunctionalImpl.new` |
| `torch::nn::FunctionalImpl::forward` | `RbTorchAI::Nn::FunctionalImpl#forward` |
| `torch::nn::FunctionalImpl::is_serializable` | `RbTorchAI::Nn::FunctionalImpl#is_serializable` |
| `torch::nn::FunctionalImpl::operator()` | `RbTorchAI::Nn::FunctionalImpl#call` |
| `torch::nn::FunctionalImpl::pretty_print` | `RbTorchAI::Nn::FunctionalImpl#pretty_print` |
| `torch::nn::FunctionalImpl::reset` | `RbTorchAI::Nn::FunctionalImpl#reset` |
| `torch::nn::GELUImpl::GELUImpl` | `RbTorchAI::Nn::GELUImpl.new` |
| `torch::nn::GELUImpl::forward` | `RbTorchAI::Nn::GELUImpl#forward` |
| `torch::nn::GELUImpl::pretty_print` | `RbTorchAI::Nn::GELUImpl#pretty_print` |
| `torch::nn::GELUImpl::reset` | `RbTorchAI::Nn::GELUImpl#reset` |
| `torch::nn::GLUImpl::GLUImpl` | `RbTorchAI::Nn::GLUImpl.new` |
| `torch::nn::GLUImpl::forward` | `RbTorchAI::Nn::GLUImpl#forward` |
| `torch::nn::GLUImpl::pretty_print` | `RbTorchAI::Nn::GLUImpl#pretty_print` |
| `torch::nn::GLUImpl::reset` | `RbTorchAI::Nn::GLUImpl#reset` |
| `torch::nn::GRUCellImpl::GRUCellImpl` | `RbTorchAI::Nn::GRUCellImpl.new` |
| `torch::nn::GRUCellImpl::forward` | `RbTorchAI::Nn::GRUCellImpl#forward` |
| `torch::nn::GRUImpl::GRUImpl` | `RbTorchAI::Nn::GRUImpl.new` |
| `torch::nn::GRUImpl::forward` | `RbTorchAI::Nn::GRUImpl#forward` |
| `torch::nn::GRUImpl::forward_with_packed_input` | `RbTorchAI::Nn::GRUImpl#forward_with_packed_input` |
| `torch::nn::GroupNormImpl::GroupNormImpl` | `RbTorchAI::Nn::GroupNormImpl.new` |
| `torch::nn::GroupNormImpl::forward` | `RbTorchAI::Nn::GroupNormImpl#forward` |
| `torch::nn::GroupNormImpl::pretty_print` | `RbTorchAI::Nn::GroupNormImpl#pretty_print` |
| `torch::nn::GroupNormImpl::reset` | `RbTorchAI::Nn::GroupNormImpl#reset` |
| `torch::nn::GroupNormImpl::reset_parameters` | `RbTorchAI::Nn::GroupNormImpl#reset_parameters` |
| `torch::nn::HardshrinkImpl::HardshrinkImpl` | `RbTorchAI::Nn::HardshrinkImpl.new` |
| `torch::nn::HardshrinkImpl::forward` | `RbTorchAI::Nn::HardshrinkImpl#forward` |
| `torch::nn::HardshrinkImpl::pretty_print` | `RbTorchAI::Nn::HardshrinkImpl#pretty_print` |
| `torch::nn::HardshrinkImpl::reset` | `RbTorchAI::Nn::HardshrinkImpl#reset` |
| `torch::nn::HardtanhImpl::HardtanhImpl` | `RbTorchAI::Nn::HardtanhImpl.new` |
| `torch::nn::HardtanhImpl::forward` | `RbTorchAI::Nn::HardtanhImpl#forward` |
| `torch::nn::HardtanhImpl::pretty_print` | `RbTorchAI::Nn::HardtanhImpl#pretty_print` |
| `torch::nn::HardtanhImpl::reset` | `RbTorchAI::Nn::HardtanhImpl#reset` |
| `torch::nn::HingeEmbeddingLossImpl::HingeEmbeddingLossImpl` | `RbTorchAI::Nn::HingeEmbeddingLossImpl.new` |
| `torch::nn::HingeEmbeddingLossImpl::forward` | `RbTorchAI::Nn::HingeEmbeddingLossImpl#forward` |
| `torch::nn::HingeEmbeddingLossImpl::pretty_print` | `RbTorchAI::Nn::HingeEmbeddingLossImpl#pretty_print` |
| `torch::nn::HingeEmbeddingLossImpl::reset` | `RbTorchAI::Nn::HingeEmbeddingLossImpl#reset` |
| `torch::nn::HuberLossImpl::HuberLossImpl` | `RbTorchAI::Nn::HuberLossImpl.new` |
| `torch::nn::HuberLossImpl::forward` | `RbTorchAI::Nn::HuberLossImpl#forward` |
| `torch::nn::HuberLossImpl::pretty_print` | `RbTorchAI::Nn::HuberLossImpl#pretty_print` |
| `torch::nn::HuberLossImpl::reset` | `RbTorchAI::Nn::HuberLossImpl#reset` |
| `torch::nn::IdentityImpl::forward` | `RbTorchAI::Nn::IdentityImpl#forward` |
| `torch::nn::IdentityImpl::pretty_print` | `RbTorchAI::Nn::IdentityImpl#pretty_print` |
| `torch::nn::IdentityImpl::reset` | `RbTorchAI::Nn::IdentityImpl#reset` |
| `torch::nn::KLDivLossImpl::KLDivLossImpl` | `RbTorchAI::Nn::KLDivLossImpl.new` |
| `torch::nn::KLDivLossImpl::forward` | `RbTorchAI::Nn::KLDivLossImpl#forward` |
| `torch::nn::KLDivLossImpl::pretty_print` | `RbTorchAI::Nn::KLDivLossImpl#pretty_print` |
| `torch::nn::KLDivLossImpl::reset` | `RbTorchAI::Nn::KLDivLossImpl#reset` |
| `torch::nn::L1LossImpl::L1LossImpl` | `RbTorchAI::Nn::L1LossImpl.new` |
| `torch::nn::L1LossImpl::forward` | `RbTorchAI::Nn::L1LossImpl#forward` |
| `torch::nn::L1LossImpl::pretty_print` | `RbTorchAI::Nn::L1LossImpl#pretty_print` |
| `torch::nn::L1LossImpl::reset` | `RbTorchAI::Nn::L1LossImpl#reset` |
| `torch::nn::LPPool1dImpl::forward` | `RbTorchAI::Nn::LPPool1dImpl#forward` |
| `torch::nn::LPPool2dImpl::forward` | `RbTorchAI::Nn::LPPool2dImpl#forward` |
| `torch::nn::LPPool3dImpl::forward` | `RbTorchAI::Nn::LPPool3dImpl#forward` |
| `torch::nn::LSTMCellImpl::LSTMCellImpl` | `RbTorchAI::Nn::LSTMCellImpl.new` |
| `torch::nn::LSTMCellImpl::forward` | `RbTorchAI::Nn::LSTMCellImpl#forward` |
| `torch::nn::LSTMImpl::LSTMImpl` | `RbTorchAI::Nn::LSTMImpl.new` |
| `torch::nn::LSTMImpl::forward` | `RbTorchAI::Nn::LSTMImpl#forward` |
| `torch::nn::LSTMImpl::forward_with_packed_input` | `RbTorchAI::Nn::LSTMImpl#forward_with_packed_input` |
| `torch::nn::LayerNormImpl::LayerNormImpl` | `RbTorchAI::Nn::LayerNormImpl.new` |
| `torch::nn::LayerNormImpl::forward` | `RbTorchAI::Nn::LayerNormImpl#forward` |
| `torch::nn::LayerNormImpl::pretty_print` | `RbTorchAI::Nn::LayerNormImpl#pretty_print` |
| `torch::nn::LayerNormImpl::reset` | `RbTorchAI::Nn::LayerNormImpl#reset` |
| `torch::nn::LayerNormImpl::reset_parameters` | `RbTorchAI::Nn::LayerNormImpl#reset_parameters` |
| `torch::nn::LeakyReLUImpl::LeakyReLUImpl` | `RbTorchAI::Nn::LeakyReLUImpl.new` |
| `torch::nn::LeakyReLUImpl::forward` | `RbTorchAI::Nn::LeakyReLUImpl#forward` |
| `torch::nn::LeakyReLUImpl::pretty_print` | `RbTorchAI::Nn::LeakyReLUImpl#pretty_print` |
| `torch::nn::LeakyReLUImpl::reset` | `RbTorchAI::Nn::LeakyReLUImpl#reset` |
| `torch::nn::LinearImpl::LinearImpl` | `RbTorchAI::Nn::LinearImpl.new` |
| `torch::nn::LinearImpl::forward` | `RbTorchAI::Nn::LinearImpl#forward` |
| `torch::nn::LinearImpl::pretty_print` | `RbTorchAI::Nn::LinearImpl#pretty_print` |
| `torch::nn::LinearImpl::reset` | `RbTorchAI::Nn::LinearImpl#reset` |
| `torch::nn::LinearImpl::reset_parameters` | `RbTorchAI::Nn::LinearImpl#reset_parameters` |
| `torch::nn::LocalResponseNormImpl::LocalResponseNormImpl` | `RbTorchAI::Nn::LocalResponseNormImpl.new` |
| `torch::nn::LocalResponseNormImpl::forward` | `RbTorchAI::Nn::LocalResponseNormImpl#forward` |
| `torch::nn::LocalResponseNormImpl::pretty_print` | `RbTorchAI::Nn::LocalResponseNormImpl#pretty_print` |
| `torch::nn::LocalResponseNormImpl::reset` | `RbTorchAI::Nn::LocalResponseNormImpl#reset` |
| `torch::nn::LogSigmoidImpl::forward` | `RbTorchAI::Nn::LogSigmoidImpl#forward` |
| `torch::nn::LogSigmoidImpl::pretty_print` | `RbTorchAI::Nn::LogSigmoidImpl#pretty_print` |
| `torch::nn::LogSigmoidImpl::reset` | `RbTorchAI::Nn::LogSigmoidImpl#reset` |
| `torch::nn::LogSoftmaxImpl::LogSoftmaxImpl` | `RbTorchAI::Nn::LogSoftmaxImpl.new` |
| `torch::nn::LogSoftmaxImpl::forward` | `RbTorchAI::Nn::LogSoftmaxImpl#forward` |
| `torch::nn::LogSoftmaxImpl::pretty_print` | `RbTorchAI::Nn::LogSoftmaxImpl#pretty_print` |
| `torch::nn::LogSoftmaxImpl::reset` | `RbTorchAI::Nn::LogSoftmaxImpl#reset` |
| `torch::nn::MSELossImpl::MSELossImpl` | `RbTorchAI::Nn::MSELossImpl.new` |
| `torch::nn::MSELossImpl::forward` | `RbTorchAI::Nn::MSELossImpl#forward` |
| `torch::nn::MSELossImpl::pretty_print` | `RbTorchAI::Nn::MSELossImpl#pretty_print` |
| `torch::nn::MSELossImpl::reset` | `RbTorchAI::Nn::MSELossImpl#reset` |
| `torch::nn::MarginRankingLossImpl::MarginRankingLossImpl` | `RbTorchAI::Nn::MarginRankingLossImpl.new` |
| `torch::nn::MarginRankingLossImpl::forward` | `RbTorchAI::Nn::MarginRankingLossImpl#forward` |
| `torch::nn::MarginRankingLossImpl::pretty_print` | `RbTorchAI::Nn::MarginRankingLossImpl#pretty_print` |
| `torch::nn::MarginRankingLossImpl::reset` | `RbTorchAI::Nn::MarginRankingLossImpl#reset` |
| `torch::nn::MaxPool1dImpl::forward` | `RbTorchAI::Nn::MaxPool1dImpl#forward` |
| `torch::nn::MaxPool1dImpl::forward_with_indices` | `RbTorchAI::Nn::MaxPool1dImpl#forward_with_indices` |
| `torch::nn::MaxPool2dImpl::forward` | `RbTorchAI::Nn::MaxPool2dImpl#forward` |
| `torch::nn::MaxPool2dImpl::forward_with_indices` | `RbTorchAI::Nn::MaxPool2dImpl#forward_with_indices` |
| `torch::nn::MaxPool3dImpl::forward` | `RbTorchAI::Nn::MaxPool3dImpl#forward` |
| `torch::nn::MaxPool3dImpl::forward_with_indices` | `RbTorchAI::Nn::MaxPool3dImpl#forward_with_indices` |
| `torch::nn::MaxUnpool1dImpl::forward` | `RbTorchAI::Nn::MaxUnpool1dImpl#forward` |
| `torch::nn::MaxUnpool2dImpl::forward` | `RbTorchAI::Nn::MaxUnpool2dImpl#forward` |
| `torch::nn::MaxUnpool3dImpl::forward` | `RbTorchAI::Nn::MaxUnpool3dImpl#forward` |
| `torch::nn::MishImpl::forward` | `RbTorchAI::Nn::MishImpl#forward` |
| `torch::nn::MishImpl::pretty_print` | `RbTorchAI::Nn::MishImpl#pretty_print` |
| `torch::nn::MishImpl::reset` | `RbTorchAI::Nn::MishImpl#reset` |
| `torch::nn::Module::Module` | `RbTorchAI::Nn::Module.new` |
| `torch::nn::Module::apply` | `RbTorchAI::Nn::Module#apply` |
| `torch::nn::Module::as` | `RbTorchAI::Nn::Module#as` |
| `torch::nn::Module::buffers` | `RbTorchAI::Nn::Module#buffers` |
| `torch::nn::Module::children` | `RbTorchAI::Nn::Module#children` |
| `torch::nn::Module::clone` | `RbTorchAI::Nn::Module#clone` |
| `torch::nn::Module::eval` | `RbTorchAI::Nn::Module#eval` |
| `torch::nn::Module::is_serializable` | `RbTorchAI::Nn::Module#is_serializable` |
| `torch::nn::Module::is_training` | `RbTorchAI::Nn::Module#is_training` |
| `torch::nn::Module::load` | `RbTorchAI::Nn::Module#load` |
| `torch::nn::Module::modules` | `RbTorchAI::Nn::Module#modules` |
| `torch::nn::Module::name` | `RbTorchAI::Nn::Module#name` |
| `torch::nn::Module::named_buffers` | `RbTorchAI::Nn::Module#named_buffers` |
| `torch::nn::Module::named_children` | `RbTorchAI::Nn::Module#named_children` |
| `torch::nn::Module::named_modules` | `RbTorchAI::Nn::Module#named_modules` |
| `torch::nn::Module::named_parameters` | `RbTorchAI::Nn::Module#named_parameters` |
| `torch::nn::Module::operator=` | `RbTorchAI::Nn::Module#assign` |
| `torch::nn::Module::parameters` | `RbTorchAI::Nn::Module#parameters` |
| `torch::nn::Module::pretty_print` | `RbTorchAI::Nn::Module#pretty_print` |
| `torch::nn::Module::register_buffer` | `RbTorchAI::Nn::Module#register_buffer` |
| `torch::nn::Module::register_module` | `RbTorchAI::Nn::Module#register_module` |
| `torch::nn::Module::register_parameter` | `RbTorchAI::Nn::Module#register_parameter` |
| `torch::nn::Module::replace_module` | `RbTorchAI::Nn::Module#replace_module` |
| `torch::nn::Module::save` | `RbTorchAI::Nn::Module#save` |
| `torch::nn::Module::to` | `RbTorchAI::Nn::Module#to` |
| `torch::nn::Module::train` | `RbTorchAI::Nn::Module#train` |
| `torch::nn::Module::unregister_module` | `RbTorchAI::Nn::Module#unregister_module` |
| `torch::nn::Module::zero_grad` | `RbTorchAI::Nn::Module#zero_grad` |
| `torch::nn::Module::~Module` | `RbTorchAI::Nn::Module#close` |
| `torch::nn::ModuleHolder::ModuleHolder` | `RbTorchAI::Nn::ModuleHolder.new` |
| `torch::nn::ModuleHolder::get` | `RbTorchAI::Nn::ModuleHolder#get` |
| `torch::nn::ModuleHolder::is_empty` | `RbTorchAI::Nn::ModuleHolder#is_empty` |
| `torch::nn::ModuleHolder::operator bool` | `RbTorchAI::Nn::ModuleHolder#to_bool` |
| `torch::nn::ModuleHolder::operator()` | `RbTorchAI::Nn::ModuleHolder#call` |
| `torch::nn::ModuleHolder::operator*` | `RbTorchAI::Nn::ModuleHolder#deref` |
| `torch::nn::ModuleHolder::operator->` | `RbTorchAI::Nn::ModuleHolder#get` |
| `torch::nn::ModuleHolder::operator[]` | `RbTorchAI::Nn::ModuleHolder#[]` |
| `torch::nn::ModuleHolder::ptr` | `RbTorchAI::Nn::ModuleHolder#ptr` |
| `torch::nn::MultiLabelMarginLossImpl::MultiLabelMarginLossImpl` | `RbTorchAI::Nn::MultiLabelMarginLossImpl.new` |
| `torch::nn::MultiLabelMarginLossImpl::forward` | `RbTorchAI::Nn::MultiLabelMarginLossImpl#forward` |
| `torch::nn::MultiLabelMarginLossImpl::pretty_print` | `RbTorchAI::Nn::MultiLabelMarginLossImpl#pretty_print` |
| `torch::nn::MultiLabelMarginLossImpl::reset` | `RbTorchAI::Nn::MultiLabelMarginLossImpl#reset` |
| `torch::nn::MultiLabelSoftMarginLossImpl::MultiLabelSoftMarginLossImpl` | `RbTorchAI::Nn::MultiLabelSoftMarginLossImpl.new` |
| `torch::nn::MultiLabelSoftMarginLossImpl::forward` | `RbTorchAI::Nn::MultiLabelSoftMarginLossImpl#forward` |
| `torch::nn::MultiLabelSoftMarginLossImpl::pretty_print` | `RbTorchAI::Nn::MultiLabelSoftMarginLossImpl#pretty_print` |
| `torch::nn::MultiLabelSoftMarginLossImpl::reset` | `RbTorchAI::Nn::MultiLabelSoftMarginLossImpl#reset` |
| `torch::nn::MultiMarginLossImpl::MultiMarginLossImpl` | `RbTorchAI::Nn::MultiMarginLossImpl.new` |
| `torch::nn::MultiMarginLossImpl::forward` | `RbTorchAI::Nn::MultiMarginLossImpl#forward` |
| `torch::nn::MultiMarginLossImpl::pretty_print` | `RbTorchAI::Nn::MultiMarginLossImpl#pretty_print` |
| `torch::nn::MultiMarginLossImpl::reset` | `RbTorchAI::Nn::MultiMarginLossImpl#reset` |
| `torch::nn::MultiheadAttentionImpl::MultiheadAttentionImpl` | `RbTorchAI::Nn::MultiheadAttentionImpl.new` |
| `torch::nn::MultiheadAttentionImpl::_reset_parameters` | `RbTorchAI::Nn::MultiheadAttentionImpl#_reset_parameters` |
| `torch::nn::MultiheadAttentionImpl::forward` | `RbTorchAI::Nn::MultiheadAttentionImpl#forward` |
| `torch::nn::MultiheadAttentionImpl::reset` | `RbTorchAI::Nn::MultiheadAttentionImpl#reset` |
| `torch::nn::NLLLossImpl::NLLLossImpl` | `RbTorchAI::Nn::NLLLossImpl.new` |
| `torch::nn::NLLLossImpl::forward` | `RbTorchAI::Nn::NLLLossImpl#forward` |
| `torch::nn::NLLLossImpl::pretty_print` | `RbTorchAI::Nn::NLLLossImpl#pretty_print` |
| `torch::nn::NLLLossImpl::reset` | `RbTorchAI::Nn::NLLLossImpl#reset` |
| `torch::nn::PReLUImpl::PReLUImpl` | `RbTorchAI::Nn::PReLUImpl.new` |
| `torch::nn::PReLUImpl::forward` | `RbTorchAI::Nn::PReLUImpl#forward` |
| `torch::nn::PReLUImpl::pretty_print` | `RbTorchAI::Nn::PReLUImpl#pretty_print` |
| `torch::nn::PReLUImpl::reset` | `RbTorchAI::Nn::PReLUImpl#reset` |
| `torch::nn::ParameterDictImpl::ParameterDictImpl` | `RbTorchAI::Nn::ParameterDictImpl.new` |
| `torch::nn::ParameterDictImpl::begin` | `RbTorchAI::Nn::ParameterDictImpl#begin` |
| `torch::nn::ParameterDictImpl::clear` | `RbTorchAI::Nn::ParameterDictImpl#clear` |
| `torch::nn::ParameterDictImpl::contains` | `RbTorchAI::Nn::ParameterDictImpl#contains` |
| `torch::nn::ParameterDictImpl::empty` | `RbTorchAI::Nn::ParameterDictImpl#empty` |
| `torch::nn::ParameterDictImpl::end` | `RbTorchAI::Nn::ParameterDictImpl#end` |
| `torch::nn::ParameterDictImpl::get` | `RbTorchAI::Nn::ParameterDictImpl#get` |
| `torch::nn::ParameterDictImpl::insert` | `RbTorchAI::Nn::ParameterDictImpl#insert` |
| `torch::nn::ParameterDictImpl::keys` | `RbTorchAI::Nn::ParameterDictImpl#keys` |
| `torch::nn::ParameterDictImpl::operator[]` | `RbTorchAI::Nn::ParameterDictImpl#[]` |
| `torch::nn::ParameterDictImpl::pop` | `RbTorchAI::Nn::ParameterDictImpl#pop` |
| `torch::nn::ParameterDictImpl::pretty_print` | `RbTorchAI::Nn::ParameterDictImpl#pretty_print` |
| `torch::nn::ParameterDictImpl::reset` | `RbTorchAI::Nn::ParameterDictImpl#reset` |
| `torch::nn::ParameterDictImpl::size` | `RbTorchAI::Nn::ParameterDictImpl#size` |
| `torch::nn::ParameterDictImpl::update` | `RbTorchAI::Nn::ParameterDictImpl#update` |
| `torch::nn::ParameterDictImpl::values` | `RbTorchAI::Nn::ParameterDictImpl#values` |
| `torch::nn::ParameterListImpl::ParameterListImpl` | `RbTorchAI::Nn::ParameterListImpl.new` |
| `torch::nn::ParameterListImpl::append` | `RbTorchAI::Nn::ParameterListImpl#append` |
| `torch::nn::ParameterListImpl::at` | `RbTorchAI::Nn::ParameterListImpl#at` |
| `torch::nn::ParameterListImpl::begin` | `RbTorchAI::Nn::ParameterListImpl#begin` |
| `torch::nn::ParameterListImpl::end` | `RbTorchAI::Nn::ParameterListImpl#end` |
| `torch::nn::ParameterListImpl::extend` | `RbTorchAI::Nn::ParameterListImpl#extend` |
| `torch::nn::ParameterListImpl::is_empty` | `RbTorchAI::Nn::ParameterListImpl#is_empty` |
| `torch::nn::ParameterListImpl::operator+=` | `RbTorchAI::Nn::ParameterListImpl#add_assign` |
| `torch::nn::ParameterListImpl::operator[]` | `RbTorchAI::Nn::ParameterListImpl#[]` |
| `torch::nn::ParameterListImpl::pretty_print` | `RbTorchAI::Nn::ParameterListImpl#pretty_print` |
| `torch::nn::ParameterListImpl::reset` | `RbTorchAI::Nn::ParameterListImpl#reset` |
| `torch::nn::ParameterListImpl::size` | `RbTorchAI::Nn::ParameterListImpl#size` |
| `torch::nn::PixelShuffleOptions::PixelShuffleOptions` | `RbTorchAI::Nn::PixelShuffleOptions.new` |
| `torch::nn::PixelShuffleOptions::upscale_factor` | `RbTorchAI::Nn::PixelShuffleOptions#upscale_factor` |
| `torch::nn::PixelUnshuffleOptions::PixelUnshuffleOptions` | `RbTorchAI::Nn::PixelUnshuffleOptions.new` |
| `torch::nn::PixelUnshuffleOptions::downscale_factor` | `RbTorchAI::Nn::PixelUnshuffleOptions#downscale_factor` |
| `torch::nn::PoissonNLLLossImpl::PoissonNLLLossImpl` | `RbTorchAI::Nn::PoissonNLLLossImpl.new` |
| `torch::nn::PoissonNLLLossImpl::forward` | `RbTorchAI::Nn::PoissonNLLLossImpl#forward` |
| `torch::nn::PoissonNLLLossImpl::pretty_print` | `RbTorchAI::Nn::PoissonNLLLossImpl#pretty_print` |
| `torch::nn::PoissonNLLLossImpl::reset` | `RbTorchAI::Nn::PoissonNLLLossImpl#reset` |
| `torch::nn::RNNCellImpl::RNNCellImpl` | `RbTorchAI::Nn::RNNCellImpl.new` |
| `torch::nn::RNNCellImpl::forward` | `RbTorchAI::Nn::RNNCellImpl#forward` |
| `torch::nn::RNNImpl::RNNImpl` | `RbTorchAI::Nn::RNNImpl.new` |
| `torch::nn::RNNImpl::forward` | `RbTorchAI::Nn::RNNImpl#forward` |
| `torch::nn::RNNImpl::forward_with_packed_input` | `RbTorchAI::Nn::RNNImpl#forward_with_packed_input` |
| `torch::nn::RReLUImpl::RReLUImpl` | `RbTorchAI::Nn::RReLUImpl.new` |
| `torch::nn::RReLUImpl::forward` | `RbTorchAI::Nn::RReLUImpl#forward` |
| `torch::nn::RReLUImpl::pretty_print` | `RbTorchAI::Nn::RReLUImpl#pretty_print` |
| `torch::nn::RReLUImpl::reset` | `RbTorchAI::Nn::RReLUImpl#reset` |
| `torch::nn::ReLU6Impl::ReLU6Impl` | `RbTorchAI::Nn::ReLU6Impl.new` |
| `torch::nn::ReLU6Impl::forward` | `RbTorchAI::Nn::ReLU6Impl#forward` |
| `torch::nn::ReLU6Impl::pretty_print` | `RbTorchAI::Nn::ReLU6Impl#pretty_print` |
| `torch::nn::ReLU6Impl::reset` | `RbTorchAI::Nn::ReLU6Impl#reset` |
| `torch::nn::ReLUImpl::ReLUImpl` | `RbTorchAI::Nn::ReLUImpl.new` |
| `torch::nn::ReLUImpl::forward` | `RbTorchAI::Nn::ReLUImpl#forward` |
| `torch::nn::ReLUImpl::pretty_print` | `RbTorchAI::Nn::ReLUImpl#pretty_print` |
| `torch::nn::ReLUImpl::reset` | `RbTorchAI::Nn::ReLUImpl#reset` |
| `torch::nn::SELUImpl::SELUImpl` | `RbTorchAI::Nn::SELUImpl.new` |
| `torch::nn::SELUImpl::forward` | `RbTorchAI::Nn::SELUImpl#forward` |
| `torch::nn::SELUImpl::pretty_print` | `RbTorchAI::Nn::SELUImpl#pretty_print` |
| `torch::nn::SELUImpl::reset` | `RbTorchAI::Nn::SELUImpl#reset` |
| `torch::nn::Sequential::Sequential` | `RbTorchAI::Nn::Sequential.new` |
| `torch::nn::SiLUImpl::forward` | `RbTorchAI::Nn::SiLUImpl#forward` |
| `torch::nn::SiLUImpl::pretty_print` | `RbTorchAI::Nn::SiLUImpl#pretty_print` |
| `torch::nn::SiLUImpl::reset` | `RbTorchAI::Nn::SiLUImpl#reset` |
| `torch::nn::SigmoidImpl::forward` | `RbTorchAI::Nn::SigmoidImpl#forward` |
| `torch::nn::SigmoidImpl::pretty_print` | `RbTorchAI::Nn::SigmoidImpl#pretty_print` |
| `torch::nn::SigmoidImpl::reset` | `RbTorchAI::Nn::SigmoidImpl#reset` |
| `torch::nn::SmoothL1LossImpl::SmoothL1LossImpl` | `RbTorchAI::Nn::SmoothL1LossImpl.new` |
| `torch::nn::SmoothL1LossImpl::forward` | `RbTorchAI::Nn::SmoothL1LossImpl#forward` |
| `torch::nn::SmoothL1LossImpl::pretty_print` | `RbTorchAI::Nn::SmoothL1LossImpl#pretty_print` |
| `torch::nn::SmoothL1LossImpl::reset` | `RbTorchAI::Nn::SmoothL1LossImpl#reset` |
| `torch::nn::SoftMarginLossImpl::SoftMarginLossImpl` | `RbTorchAI::Nn::SoftMarginLossImpl.new` |
| `torch::nn::SoftMarginLossImpl::forward` | `RbTorchAI::Nn::SoftMarginLossImpl#forward` |
| `torch::nn::SoftMarginLossImpl::pretty_print` | `RbTorchAI::Nn::SoftMarginLossImpl#pretty_print` |
| `torch::nn::SoftMarginLossImpl::reset` | `RbTorchAI::Nn::SoftMarginLossImpl#reset` |
| `torch::nn::Softmax2dImpl::forward` | `RbTorchAI::Nn::Softmax2dImpl#forward` |
| `torch::nn::Softmax2dImpl::pretty_print` | `RbTorchAI::Nn::Softmax2dImpl#pretty_print` |
| `torch::nn::Softmax2dImpl::reset` | `RbTorchAI::Nn::Softmax2dImpl#reset` |
| `torch::nn::SoftmaxImpl::SoftmaxImpl` | `RbTorchAI::Nn::SoftmaxImpl.new` |
| `torch::nn::SoftmaxImpl::forward` | `RbTorchAI::Nn::SoftmaxImpl#forward` |
| `torch::nn::SoftmaxImpl::pretty_print` | `RbTorchAI::Nn::SoftmaxImpl#pretty_print` |
| `torch::nn::SoftmaxImpl::reset` | `RbTorchAI::Nn::SoftmaxImpl#reset` |
| `torch::nn::SoftminImpl::SoftminImpl` | `RbTorchAI::Nn::SoftminImpl.new` |
| `torch::nn::SoftminImpl::forward` | `RbTorchAI::Nn::SoftminImpl#forward` |
| `torch::nn::SoftminImpl::pretty_print` | `RbTorchAI::Nn::SoftminImpl#pretty_print` |
| `torch::nn::SoftminImpl::reset` | `RbTorchAI::Nn::SoftminImpl#reset` |
| `torch::nn::SoftplusImpl::SoftplusImpl` | `RbTorchAI::Nn::SoftplusImpl.new` |
| `torch::nn::SoftplusImpl::forward` | `RbTorchAI::Nn::SoftplusImpl#forward` |
| `torch::nn::SoftplusImpl::pretty_print` | `RbTorchAI::Nn::SoftplusImpl#pretty_print` |
| `torch::nn::SoftplusImpl::reset` | `RbTorchAI::Nn::SoftplusImpl#reset` |
| `torch::nn::SoftshrinkImpl::SoftshrinkImpl` | `RbTorchAI::Nn::SoftshrinkImpl.new` |
| `torch::nn::SoftshrinkImpl::forward` | `RbTorchAI::Nn::SoftshrinkImpl#forward` |
| `torch::nn::SoftshrinkImpl::pretty_print` | `RbTorchAI::Nn::SoftshrinkImpl#pretty_print` |
| `torch::nn::SoftshrinkImpl::reset` | `RbTorchAI::Nn::SoftshrinkImpl#reset` |
| `torch::nn::SoftsignImpl::forward` | `RbTorchAI::Nn::SoftsignImpl#forward` |
| `torch::nn::SoftsignImpl::pretty_print` | `RbTorchAI::Nn::SoftsignImpl#pretty_print` |
| `torch::nn::SoftsignImpl::reset` | `RbTorchAI::Nn::SoftsignImpl#reset` |
| `torch::nn::TanhImpl::forward` | `RbTorchAI::Nn::TanhImpl#forward` |
| `torch::nn::TanhImpl::pretty_print` | `RbTorchAI::Nn::TanhImpl#pretty_print` |
| `torch::nn::TanhImpl::reset` | `RbTorchAI::Nn::TanhImpl#reset` |
| `torch::nn::TanhshrinkImpl::forward` | `RbTorchAI::Nn::TanhshrinkImpl#forward` |
| `torch::nn::TanhshrinkImpl::pretty_print` | `RbTorchAI::Nn::TanhshrinkImpl#pretty_print` |
| `torch::nn::TanhshrinkImpl::reset` | `RbTorchAI::Nn::TanhshrinkImpl#reset` |
| `torch::nn::ThresholdImpl::ThresholdImpl` | `RbTorchAI::Nn::ThresholdImpl.new` |
| `torch::nn::ThresholdImpl::forward` | `RbTorchAI::Nn::ThresholdImpl#forward` |
| `torch::nn::ThresholdImpl::pretty_print` | `RbTorchAI::Nn::ThresholdImpl#pretty_print` |
| `torch::nn::ThresholdImpl::reset` | `RbTorchAI::Nn::ThresholdImpl#reset` |
| `torch::nn::TransformerDecoderImpl::TransformerDecoderImpl` | `RbTorchAI::Nn::TransformerDecoderImpl.new` |
| `torch::nn::TransformerDecoderImpl::forward` | `RbTorchAI::Nn::TransformerDecoderImpl#forward` |
| `torch::nn::TransformerDecoderImpl::reset` | `RbTorchAI::Nn::TransformerDecoderImpl#reset` |
| `torch::nn::TransformerDecoderImpl::reset_parameters` | `RbTorchAI::Nn::TransformerDecoderImpl#reset_parameters` |
| `torch::nn::TransformerEncoderImpl::TransformerEncoderImpl` | `RbTorchAI::Nn::TransformerEncoderImpl.new` |
| `torch::nn::TransformerEncoderImpl::forward` | `RbTorchAI::Nn::TransformerEncoderImpl#forward` |
| `torch::nn::TransformerEncoderImpl::reset` | `RbTorchAI::Nn::TransformerEncoderImpl#reset` |
| `torch::nn::TransformerEncoderImpl::reset_parameters` | `RbTorchAI::Nn::TransformerEncoderImpl#reset_parameters` |
| `torch::nn::TransformerEncoderLayerImpl::TransformerEncoderLayerImpl` | `RbTorchAI::Nn::TransformerEncoderLayerImpl.new` |
| `torch::nn::TransformerEncoderLayerImpl::forward` | `RbTorchAI::Nn::TransformerEncoderLayerImpl#forward` |
| `torch::nn::TransformerEncoderLayerImpl::reset` | `RbTorchAI::Nn::TransformerEncoderLayerImpl#reset` |
| `torch::nn::TransformerEncoderLayerImpl::reset_parameters` | `RbTorchAI::Nn::TransformerEncoderLayerImpl#reset_parameters` |
| `torch::nn::TransformerImpl::TransformerImpl` | `RbTorchAI::Nn::TransformerImpl.new` |
| `torch::nn::TransformerImpl::forward` | `RbTorchAI::Nn::TransformerImpl#forward` |
| `torch::nn::TransformerImpl::generate_square_subsequent_mask` | `RbTorchAI::Nn::TransformerImpl.generate_square_subsequent_mask` |
| `torch::nn::TransformerImpl::reset` | `RbTorchAI::Nn::TransformerImpl#reset` |
| `torch::nn::TransformerImpl::reset_parameters` | `RbTorchAI::Nn::TransformerImpl#reset_parameters` |
| `torch::nn::TripletMarginLossImpl::TripletMarginLossImpl` | `RbTorchAI::Nn::TripletMarginLossImpl.new` |
| `torch::nn::TripletMarginLossImpl::forward` | `RbTorchAI::Nn::TripletMarginLossImpl#forward` |
| `torch::nn::TripletMarginLossImpl::pretty_print` | `RbTorchAI::Nn::TripletMarginLossImpl#pretty_print` |
| `torch::nn::TripletMarginLossImpl::reset` | `RbTorchAI::Nn::TripletMarginLossImpl#reset` |
| `torch::nn::TripletMarginWithDistanceLossImpl::TripletMarginWithDistanceLossImpl` | `RbTorchAI::Nn::TripletMarginWithDistanceLossImpl.new` |
| `torch::nn::TripletMarginWithDistanceLossImpl::forward` | `RbTorchAI::Nn::TripletMarginWithDistanceLossImpl#forward` |
| `torch::nn::TripletMarginWithDistanceLossImpl::pretty_print` | `RbTorchAI::Nn::TripletMarginWithDistanceLossImpl#pretty_print` |
| `torch::nn::TripletMarginWithDistanceLossImpl::reset` | `RbTorchAI::Nn::TripletMarginWithDistanceLossImpl#reset` |
| `torch::nn::UnflattenImpl::UnflattenImpl` | `RbTorchAI::Nn::UnflattenImpl.new` |
| `torch::nn::UnflattenImpl::forward` | `RbTorchAI::Nn::UnflattenImpl#forward` |
| `torch::nn::UnflattenImpl::pretty_print` | `RbTorchAI::Nn::UnflattenImpl#pretty_print` |
| `torch::nn::UnflattenImpl::reset` | `RbTorchAI::Nn::UnflattenImpl#reset` |
| `torch::nn::UnfoldOptions::UnfoldOptions` | `RbTorchAI::Nn::UnfoldOptions.new` |
| `torch::nn::UnfoldOptions::dilation` | `RbTorchAI::Nn::UnfoldOptions#dilation` |
| `torch::nn::UnfoldOptions::kernel_size` | `RbTorchAI::Nn::UnfoldOptions#kernel_size` |
| `torch::nn::UnfoldOptions::padding` | `RbTorchAI::Nn::UnfoldOptions#padding` |
| `torch::nn::UnfoldOptions::stride` | `RbTorchAI::Nn::UnfoldOptions#stride` |
| `torch::nn::UpsampleOptions::align_corners` | `RbTorchAI::Nn::UpsampleOptions#align_corners` |
| `torch::nn::UpsampleOptions::mode` | `RbTorchAI::Nn::UpsampleOptions#mode` |
| `torch::nn::UpsampleOptions::scale_factor` | `RbTorchAI::Nn::UpsampleOptions#scale_factor` |
| `torch::nn::UpsampleOptions::size` | `RbTorchAI::Nn::UpsampleOptions#size` |
| `torch::nn::utils::rnn::PackedSequence::batch_sizes` | `RbTorchAI::Nn::Utils::Rnn::PackedSequence#batch_sizes` |
| `torch::nn::utils::rnn::PackedSequence::data` | `RbTorchAI::Nn::Utils::Rnn::PackedSequence#data` |
| `torch::nn::utils::rnn::PackedSequence::sorted_indices` | `RbTorchAI::Nn::Utils::Rnn::PackedSequence#sorted_indices` |
| `torch::nn::utils::rnn::PackedSequence::to` | `RbTorchAI::Nn::Utils::Rnn::PackedSequence#to` |
| `torch::nn::utils::rnn::PackedSequence::unsorted_indices` | `RbTorchAI::Nn::Utils::Rnn::PackedSequence#unsorted_indices` |

## 0.7 — Dane i optymalizatory (0.7.0)

178 wpisów interfejsu, w tym konstruktory klas bazowych, operatory i destruktory.
Klasy abstrakcyjne opisują kontrakt dla implementacji konkretnych.
Mapowania obejmują adaptery Ruby. [Zakres i ograniczenia](README.md#dane-i-optymalizatory-w-070).
Liczba wpisów nie określa pokrycia przeciążeń.

| PyTorch C++ | Ruby |
|---|---|
| `torch::data::DataLoaderBase::DataLoaderBase` | `RbTorchAI::Data::DataLoaderBase.new` |
| `torch::data::DataLoaderBase::begin` | `RbTorchAI::Data::DataLoaderBase#begin` |
| `torch::data::DataLoaderBase::end` | `RbTorchAI::Data::DataLoaderBase#end` |
| `torch::data::DataLoaderBase::join` | `RbTorchAI::Data::DataLoaderBase#join` |
| `torch::data::DataLoaderBase::operator=` | `RbTorchAI::Data::DataLoaderBase#assign` |
| `torch::data::DataLoaderBase::options` | `RbTorchAI::Data::DataLoaderBase#options` |
| `torch::data::DataLoaderBase::~DataLoaderBase` | `RbTorchAI::Data::DataLoaderBase#close` |
| `torch::data::DataLoaderOptions::DataLoaderOptions` | `RbTorchAI::Data::DataLoaderOptions.new` |
| `torch::data::DataLoaderOptions::batch_size` | `RbTorchAI::Data::DataLoaderOptions#batch_size` |
| `torch::data::DataLoaderOptions::drop_last` | `RbTorchAI::Data::DataLoaderOptions#drop_last` |
| `torch::data::DataLoaderOptions::enforce_ordering` | `RbTorchAI::Data::DataLoaderOptions#enforce_ordering` |
| `torch::data::DataLoaderOptions::max_jobs` | `RbTorchAI::Data::DataLoaderOptions#max_jobs` |
| `torch::data::DataLoaderOptions::timeout` | `RbTorchAI::Data::DataLoaderOptions#timeout` |
| `torch::data::DataLoaderOptions::workers` | `RbTorchAI::Data::DataLoaderOptions#workers` |
| `torch::data::Example::Example` | `RbTorchAI::Data::Example.new` |
| `torch::data::Iterator::Iterator` | `RbTorchAI::Data::Iterator.new` |
| `torch::data::Iterator::operator!=` | `RbTorchAI::Data::Iterator#!=` |
| `torch::data::Iterator::operator*` | `RbTorchAI::Data::Iterator#deref` |
| `torch::data::Iterator::operator++` | `RbTorchAI::Data::Iterator#increment` |
| `torch::data::Iterator::operator->` | `RbTorchAI::Data::Iterator#get` |
| `torch::data::Iterator::operator==` | `RbTorchAI::Data::Iterator#==` |
| `torch::data::StatefulDataLoader::StatefulDataLoader` | `RbTorchAI::Data::StatefulDataLoader.new` |
| `torch::data::StatelessDataLoader::StatelessDataLoader` | `RbTorchAI::Data::StatelessDataLoader.new` |
| `torch::data::datasets::BatchDataset::get_batch` | `RbTorchAI::Data::Datasets::BatchDataset#get_batch` |
| `torch::data::datasets::BatchDataset::map` | `RbTorchAI::Data::Datasets::BatchDataset#map` |
| `torch::data::datasets::BatchDataset::size` | `RbTorchAI::Data::Datasets::BatchDataset#size` |
| `torch::data::datasets::BatchDataset::~BatchDataset` | `RbTorchAI::Data::Datasets::BatchDataset#close` |
| `torch::data::datasets::ChunkDataReader::chunk_count` | `RbTorchAI::Data::Datasets::ChunkDataReader#chunk_count` |
| `torch::data::datasets::ChunkDataReader::read_chunk` | `RbTorchAI::Data::Datasets::ChunkDataReader#read_chunk` |
| `torch::data::datasets::ChunkDataReader::reset` | `RbTorchAI::Data::Datasets::ChunkDataReader#reset` |
| `torch::data::datasets::ChunkDataReader::~ChunkDataReader` | `RbTorchAI::Data::Datasets::ChunkDataReader#close` |
| `torch::data::datasets::ChunkDataset::ChunkDataset` | `RbTorchAI::Data::Datasets::ChunkDataset.new` |
| `torch::data::datasets::ChunkDataset::chunk_sampler` | `RbTorchAI::Data::Datasets::ChunkDataset#chunk_sampler` |
| `torch::data::datasets::ChunkDataset::get_batch` | `RbTorchAI::Data::Datasets::ChunkDataset#get_batch` |
| `torch::data::datasets::ChunkDataset::load` | `RbTorchAI::Data::Datasets::ChunkDataset#load` |
| `torch::data::datasets::ChunkDataset::reset` | `RbTorchAI::Data::Datasets::ChunkDataset#reset` |
| `torch::data::datasets::ChunkDataset::save` | `RbTorchAI::Data::Datasets::ChunkDataset#save` |
| `torch::data::datasets::ChunkDataset::size` | `RbTorchAI::Data::Datasets::ChunkDataset#size` |
| `torch::data::datasets::ChunkDataset::~ChunkDataset` | `RbTorchAI::Data::Datasets::ChunkDataset#close` |
| `torch::data::datasets::Dataset::get` | `RbTorchAI::Data::Datasets::Dataset#get` |
| `torch::data::datasets::Dataset::get_batch` | `RbTorchAI::Data::Datasets::Dataset#get_batch` |
| `torch::data::datasets::MNIST::MNIST` | `RbTorchAI::Data::Datasets::MNIST.new` |
| `torch::data::datasets::MNIST::get` | `RbTorchAI::Data::Datasets::MNIST#get` |
| `torch::data::datasets::MNIST::images` | `RbTorchAI::Data::Datasets::MNIST#images` |
| `torch::data::datasets::MNIST::is_train` | `RbTorchAI::Data::Datasets::MNIST#is_train` |
| `torch::data::datasets::MNIST::size` | `RbTorchAI::Data::Datasets::MNIST#size` |
| `torch::data::datasets::MNIST::targets` | `RbTorchAI::Data::Datasets::MNIST#targets` |
| `torch::data::datasets::MapDataset::MapDataset` | `RbTorchAI::Data::Datasets::MapDataset.new` |
| `torch::data::datasets::MapDataset::dataset` | `RbTorchAI::Data::Datasets::MapDataset#dataset` |
| `torch::data::datasets::MapDataset::get_batch` | `RbTorchAI::Data::Datasets::MapDataset#get_batch` |
| `torch::data::datasets::MapDataset::reset` | `RbTorchAI::Data::Datasets::MapDataset#reset` |
| `torch::data::datasets::MapDataset::size` | `RbTorchAI::Data::Datasets::MapDataset#size` |
| `torch::data::datasets::MapDataset::transform` | `RbTorchAI::Data::Datasets::MapDataset#transform` |
| `torch::data::datasets::SharedBatchDataset::SharedBatchDataset` | `RbTorchAI::Data::Datasets::SharedBatchDataset.new` |
| `torch::data::datasets::SharedBatchDataset::get_batch` | `RbTorchAI::Data::Datasets::SharedBatchDataset#get_batch` |
| `torch::data::datasets::SharedBatchDataset::operator*` | `RbTorchAI::Data::Datasets::SharedBatchDataset#deref` |
| `torch::data::datasets::SharedBatchDataset::operator->` | `RbTorchAI::Data::Datasets::SharedBatchDataset#get` |
| `torch::data::datasets::SharedBatchDataset::reset` | `RbTorchAI::Data::Datasets::SharedBatchDataset#reset` |
| `torch::data::datasets::SharedBatchDataset::size` | `RbTorchAI::Data::Datasets::SharedBatchDataset#size` |
| `torch::data::datasets::StatefulDataset::load` | `RbTorchAI::Data::Datasets::StatefulDataset#load` |
| `torch::data::datasets::StatefulDataset::reset` | `RbTorchAI::Data::Datasets::StatefulDataset#reset` |
| `torch::data::datasets::StatefulDataset::save` | `RbTorchAI::Data::Datasets::StatefulDataset#save` |
| `torch::data::samplers::DistributedRandomSampler::DistributedRandomSampler` | `RbTorchAI::Data::Samplers::DistributedRandomSampler.new` |
| `torch::data::samplers::DistributedRandomSampler::index` | `RbTorchAI::Data::Samplers::DistributedRandomSampler#index` |
| `torch::data::samplers::DistributedRandomSampler::load` | `RbTorchAI::Data::Samplers::DistributedRandomSampler#load` |
| `torch::data::samplers::DistributedRandomSampler::next` | `RbTorchAI::Data::Samplers::DistributedRandomSampler#next` |
| `torch::data::samplers::DistributedRandomSampler::reset` | `RbTorchAI::Data::Samplers::DistributedRandomSampler#reset` |
| `torch::data::samplers::DistributedRandomSampler::save` | `RbTorchAI::Data::Samplers::DistributedRandomSampler#save` |
| `torch::data::samplers::DistributedSampler::DistributedSampler` | `RbTorchAI::Data::Samplers::DistributedSampler.new` |
| `torch::data::samplers::DistributedSampler::epoch` | `RbTorchAI::Data::Samplers::DistributedSampler#epoch` |
| `torch::data::samplers::DistributedSampler::set_epoch` | `RbTorchAI::Data::Samplers::DistributedSampler#set_epoch` |
| `torch::data::samplers::DistributedSequentialSampler::DistributedSequentialSampler` | `RbTorchAI::Data::Samplers::DistributedSequentialSampler.new` |
| `torch::data::samplers::DistributedSequentialSampler::index` | `RbTorchAI::Data::Samplers::DistributedSequentialSampler#index` |
| `torch::data::samplers::DistributedSequentialSampler::load` | `RbTorchAI::Data::Samplers::DistributedSequentialSampler#load` |
| `torch::data::samplers::DistributedSequentialSampler::next` | `RbTorchAI::Data::Samplers::DistributedSequentialSampler#next` |
| `torch::data::samplers::DistributedSequentialSampler::reset` | `RbTorchAI::Data::Samplers::DistributedSequentialSampler#reset` |
| `torch::data::samplers::DistributedSequentialSampler::save` | `RbTorchAI::Data::Samplers::DistributedSequentialSampler#save` |
| `torch::data::samplers::RandomSampler::RandomSampler` | `RbTorchAI::Data::Samplers::RandomSampler.new` |
| `torch::data::samplers::RandomSampler::index` | `RbTorchAI::Data::Samplers::RandomSampler#index` |
| `torch::data::samplers::RandomSampler::load` | `RbTorchAI::Data::Samplers::RandomSampler#load` |
| `torch::data::samplers::RandomSampler::next` | `RbTorchAI::Data::Samplers::RandomSampler#next` |
| `torch::data::samplers::RandomSampler::reset` | `RbTorchAI::Data::Samplers::RandomSampler#reset` |
| `torch::data::samplers::RandomSampler::save` | `RbTorchAI::Data::Samplers::RandomSampler#save` |
| `torch::data::samplers::RandomSampler::~RandomSampler` | `RbTorchAI::Data::Samplers::RandomSampler#close` |
| `torch::data::samplers::Sampler::load` | `RbTorchAI::Data::Samplers::Sampler#load` |
| `torch::data::samplers::Sampler::next` | `RbTorchAI::Data::Samplers::Sampler#next` |
| `torch::data::samplers::Sampler::reset` | `RbTorchAI::Data::Samplers::Sampler#reset` |
| `torch::data::samplers::Sampler::save` | `RbTorchAI::Data::Samplers::Sampler#save` |
| `torch::data::samplers::Sampler::~Sampler` | `RbTorchAI::Data::Samplers::Sampler#close` |
| `torch::data::samplers::SequentialSampler::SequentialSampler` | `RbTorchAI::Data::Samplers::SequentialSampler.new` |
| `torch::data::samplers::SequentialSampler::index` | `RbTorchAI::Data::Samplers::SequentialSampler#index` |
| `torch::data::samplers::SequentialSampler::load` | `RbTorchAI::Data::Samplers::SequentialSampler#load` |
| `torch::data::samplers::SequentialSampler::next` | `RbTorchAI::Data::Samplers::SequentialSampler#next` |
| `torch::data::samplers::SequentialSampler::reset` | `RbTorchAI::Data::Samplers::SequentialSampler#reset` |
| `torch::data::samplers::SequentialSampler::save` | `RbTorchAI::Data::Samplers::SequentialSampler#save` |
| `torch::data::samplers::StreamSampler::StreamSampler` | `RbTorchAI::Data::Samplers::StreamSampler.new` |
| `torch::data::samplers::StreamSampler::load` | `RbTorchAI::Data::Samplers::StreamSampler#load` |
| `torch::data::samplers::StreamSampler::next` | `RbTorchAI::Data::Samplers::StreamSampler#next` |
| `torch::data::samplers::StreamSampler::reset` | `RbTorchAI::Data::Samplers::StreamSampler#reset` |
| `torch::data::samplers::StreamSampler::save` | `RbTorchAI::Data::Samplers::StreamSampler#save` |
| `torch::data::transforms::BatchLambda::BatchLambda` | `RbTorchAI::Data::Transforms::BatchLambda.new` |
| `torch::data::transforms::BatchLambda::apply_batch` | `RbTorchAI::Data::Transforms::BatchLambda#apply_batch` |
| `torch::data::transforms::BatchTransform::apply_batch` | `RbTorchAI::Data::Transforms::BatchTransform#apply_batch` |
| `torch::data::transforms::BatchTransform::~BatchTransform` | `RbTorchAI::Data::Transforms::BatchTransform#close` |
| `torch::data::transforms::Lambda::Lambda` | `RbTorchAI::Data::Transforms::Lambda.new` |
| `torch::data::transforms::Lambda::apply` | `RbTorchAI::Data::Transforms::Lambda#apply` |
| `torch::data::transforms::Normalize::Normalize` | `RbTorchAI::Data::Transforms::Normalize.new` |
| `torch::data::transforms::Normalize::operator()` | `RbTorchAI::Data::Transforms::Normalize#call` |
| `torch::data::transforms::TensorLambda::TensorLambda` | `RbTorchAI::Data::Transforms::TensorLambda.new` |
| `torch::data::transforms::TensorLambda::operator()` | `RbTorchAI::Data::Transforms::TensorLambda#call` |
| `torch::data::transforms::TensorTransform::apply` | `RbTorchAI::Data::Transforms::TensorTransform#apply` |
| `torch::data::transforms::TensorTransform::operator()` | `RbTorchAI::Data::Transforms::TensorTransform#call` |
| `torch::data::transforms::Transform::apply` | `RbTorchAI::Data::Transforms::Transform#apply` |
| `torch::data::transforms::Transform::apply_batch` | `RbTorchAI::Data::Transforms::Transform#apply_batch` |
| `torch::optim::Adagrad::Adagrad` | `RbTorchAI::Optim::Adagrad.new` |
| `torch::optim::Adagrad::load` | `RbTorchAI::Optim::Adagrad#load` |
| `torch::optim::Adagrad::save` | `RbTorchAI::Optim::Adagrad#save` |
| `torch::optim::Adagrad::step` | `RbTorchAI::Optim::Adagrad#step` |
| `torch::optim::Adam::Adam` | `RbTorchAI::Optim::Adam.new` |
| `torch::optim::Adam::load` | `RbTorchAI::Optim::Adam#load` |
| `torch::optim::Adam::save` | `RbTorchAI::Optim::Adam#save` |
| `torch::optim::Adam::step` | `RbTorchAI::Optim::Adam#step` |
| `torch::optim::AdamW::AdamW` | `RbTorchAI::Optim::AdamW.new` |
| `torch::optim::AdamW::load` | `RbTorchAI::Optim::AdamW#load` |
| `torch::optim::AdamW::save` | `RbTorchAI::Optim::AdamW#save` |
| `torch::optim::AdamW::step` | `RbTorchAI::Optim::AdamW#step` |
| `torch::optim::LBFGS::LBFGS` | `RbTorchAI::Optim::LBFGS.new` |
| `torch::optim::LBFGS::load` | `RbTorchAI::Optim::LBFGS#load` |
| `torch::optim::LBFGS::save` | `RbTorchAI::Optim::LBFGS#save` |
| `torch::optim::LBFGS::step` | `RbTorchAI::Optim::LBFGS#step` |
| `torch::optim::LRScheduler::LRScheduler` | `RbTorchAI::Optim::LRScheduler.new` |
| `torch::optim::LRScheduler::step` | `RbTorchAI::Optim::LRScheduler#step` |
| `torch::optim::LRScheduler::~LRScheduler` | `RbTorchAI::Optim::LRScheduler#close` |
| `torch::optim::Optimizer::Optimizer` | `RbTorchAI::Optim::Optimizer.new` |
| `torch::optim::Optimizer::add_param_group` | `RbTorchAI::Optim::Optimizer#add_param_group` |
| `torch::optim::Optimizer::add_parameters` | `RbTorchAI::Optim::Optimizer#add_parameters` |
| `torch::optim::Optimizer::defaults` | `RbTorchAI::Optim::Optimizer#defaults` |
| `torch::optim::Optimizer::load` | `RbTorchAI::Optim::Optimizer#load` |
| `torch::optim::Optimizer::operator=` | `RbTorchAI::Optim::Optimizer#assign` |
| `torch::optim::Optimizer::param_groups` | `RbTorchAI::Optim::Optimizer#param_groups` |
| `torch::optim::Optimizer::parameters` | `RbTorchAI::Optim::Optimizer#parameters` |
| `torch::optim::Optimizer::save` | `RbTorchAI::Optim::Optimizer#save` |
| `torch::optim::Optimizer::size` | `RbTorchAI::Optim::Optimizer#size` |
| `torch::optim::Optimizer::state` | `RbTorchAI::Optim::Optimizer#state` |
| `torch::optim::Optimizer::step` | `RbTorchAI::Optim::Optimizer#step` |
| `torch::optim::Optimizer::zero_grad` | `RbTorchAI::Optim::Optimizer#zero_grad` |
| `torch::optim::Optimizer::~Optimizer` | `RbTorchAI::Optim::Optimizer#close` |
| `torch::optim::OptimizerOptions::OptimizerOptions` | `RbTorchAI::Optim::OptimizerOptions.new` |
| `torch::optim::OptimizerOptions::clone` | `RbTorchAI::Optim::OptimizerOptions#clone` |
| `torch::optim::OptimizerOptions::get_lr` | `RbTorchAI::Optim::OptimizerOptions#get_lr` |
| `torch::optim::OptimizerOptions::operator=` | `RbTorchAI::Optim::OptimizerOptions#assign` |
| `torch::optim::OptimizerOptions::serialize` | `RbTorchAI::Optim::OptimizerOptions#serialize` |
| `torch::optim::OptimizerOptions::set_lr` | `RbTorchAI::Optim::OptimizerOptions#set_lr` |
| `torch::optim::OptimizerOptions::~OptimizerOptions` | `RbTorchAI::Optim::OptimizerOptions#close` |
| `torch::optim::OptimizerParamGroup::OptimizerParamGroup` | `RbTorchAI::Optim::OptimizerParamGroup.new` |
| `torch::optim::OptimizerParamGroup::has_options` | `RbTorchAI::Optim::OptimizerParamGroup#has_options` |
| `torch::optim::OptimizerParamGroup::operator=` | `RbTorchAI::Optim::OptimizerParamGroup#assign` |
| `torch::optim::OptimizerParamGroup::options` | `RbTorchAI::Optim::OptimizerParamGroup#options` |
| `torch::optim::OptimizerParamGroup::params` | `RbTorchAI::Optim::OptimizerParamGroup#params` |
| `torch::optim::OptimizerParamGroup::set_options` | `RbTorchAI::Optim::OptimizerParamGroup#set_options` |
| `torch::optim::OptimizerParamGroup::~OptimizerParamGroup` | `RbTorchAI::Optim::OptimizerParamGroup#close` |
| `torch::optim::OptimizerParamState::OptimizerParamState` | `RbTorchAI::Optim::OptimizerParamState.new` |
| `torch::optim::OptimizerParamState::clone` | `RbTorchAI::Optim::OptimizerParamState#clone` |
| `torch::optim::OptimizerParamState::operator=` | `RbTorchAI::Optim::OptimizerParamState#assign` |
| `torch::optim::OptimizerParamState::serialize` | `RbTorchAI::Optim::OptimizerParamState#serialize` |
| `torch::optim::OptimizerParamState::~OptimizerParamState` | `RbTorchAI::Optim::OptimizerParamState#close` |
| `torch::optim::RMSprop::RMSprop` | `RbTorchAI::Optim::RMSprop.new` |
| `torch::optim::RMSprop::load` | `RbTorchAI::Optim::RMSprop#load` |
| `torch::optim::RMSprop::save` | `RbTorchAI::Optim::RMSprop#save` |
| `torch::optim::RMSprop::step` | `RbTorchAI::Optim::RMSprop#step` |
| `torch::optim::ReduceLROnPlateauScheduler::ReduceLROnPlateauScheduler` | `RbTorchAI::Optim::ReduceLROnPlateauScheduler.new` |
| `torch::optim::ReduceLROnPlateauScheduler::step` | `RbTorchAI::Optim::ReduceLROnPlateauScheduler#step` |
| `torch::optim::ReduceLROnPlateauScheduler::~ReduceLROnPlateauScheduler` | `RbTorchAI::Optim::ReduceLROnPlateauScheduler#close` |
| `torch::optim::SGD::SGD` | `RbTorchAI::Optim::SGD.new` |
| `torch::optim::SGD::load` | `RbTorchAI::Optim::SGD#load` |
| `torch::optim::SGD::save` | `RbTorchAI::Optim::SGD#save` |
| `torch::optim::SGD::step` | `RbTorchAI::Optim::SGD#step` |
| `torch::optim::StepLR::StepLR` | `RbTorchAI::Optim::StepLR.new` |

## 0.8 — Serializacja i akceleratory (0.8.0)

95 mapowań nazw. [Zakres i przykłady](README.md#serializacja-i-akceleratory-w-080).
W LibTorch 2.8 brakuje metod C++ `Stream::native_handle` i `is_capturing`
dla strumieni ogólnych, CUDA i XPU. Dla CUDA wykorzystujemy CUDA Runtime,
a dla XPU adres kolejki SYCL. Pozostałe niedostępne warianty zgłaszają wyjątek.
Pełna obsługa tych sygnatur wymaga nowszych nagłówków i weryfikacji sprzętowej.
Metody `unpack3` i `priority_range` są statyczne.

| PyTorch C++ | Ruby |
|---|---|
| `at::Tensor::is_cuda` | `RbTorchAI::Tensor#is_cuda` |
| `at::cuda::canDeviceAccessPeer` | `RbTorchAI::Cuda.can_device_access_peer` |
| `at::cuda::getCurrentCUDABlasHandle` | `RbTorchAI::Cuda.get_current_cudablas_handle` |
| `at::cuda::getCurrentCUDABlasLtHandle` | `RbTorchAI::Cuda.get_current_cudablas_lt_handle` |
| `at::cuda::getCurrentCUDASolverDnHandle` | `RbTorchAI::Cuda.get_current_cudasolver_dn_handle` |
| `at::cuda::getCurrentCUDASparseHandle` | `RbTorchAI::Cuda.get_current_cudasparse_handle` |
| `at::cuda::getCurrentDeviceProperties` | `RbTorchAI::Cuda.get_current_device_properties` |
| `at::cuda::getDeviceProperties` | `RbTorchAI::Cuda.get_device_properties` |
| `at::cuda::warp_size` | `RbTorchAI::Cuda.warp_size` |
| `c10::Device::is_cuda` | `RbTorchAI::C10::Device#is_cuda` |
| `c10::Device::is_xpu` | `RbTorchAI::C10::Device#is_xpu` |
| `c10::Stream::Stream` | `RbTorchAI::C10::Stream.new` |
| `c10::Stream::device` | `RbTorchAI::C10::Stream#device` |
| `c10::Stream::device_index` | `RbTorchAI::C10::Stream#device_index` |
| `c10::Stream::device_type` | `RbTorchAI::C10::Stream#device_type` |
| `c10::Stream::hash` | `RbTorchAI::C10::Stream#hash` |
| `c10::Stream::id` | `RbTorchAI::C10::Stream#id` |
| `c10::Stream::is_capturing` | `RbTorchAI::C10::Stream#is_capturing` |
| `c10::Stream::native_handle` | `RbTorchAI::C10::Stream#native_handle` |
| `c10::Stream::operator!=` | `RbTorchAI::C10::Stream#!=` |
| `c10::Stream::operator==` | `RbTorchAI::C10::Stream#==` |
| `c10::Stream::pack3` | `RbTorchAI::C10::Stream#pack3` |
| `c10::Stream::query` | `RbTorchAI::C10::Stream#query` |
| `c10::Stream::synchronize` | `RbTorchAI::C10::Stream#synchronize` |
| `c10::Stream::unpack3` | `RbTorchAI::C10::Stream.unpack3` |
| `c10::Stream::wait` | `RbTorchAI::C10::Stream#wait` |
| `c10::cuda::CUDAStream::CUDAStream` | `RbTorchAI::C10::Cuda::CUDAStream.new` |
| `c10::cuda::CUDAStream::device` | `RbTorchAI::C10::Cuda::CUDAStream#device` |
| `c10::cuda::CUDAStream::device_index` | `RbTorchAI::C10::Cuda::CUDAStream#device_index` |
| `c10::cuda::CUDAStream::device_type` | `RbTorchAI::C10::Cuda::CUDAStream#device_type` |
| `c10::cuda::CUDAStream::id` | `RbTorchAI::C10::Cuda::CUDAStream#id` |
| `c10::cuda::CUDAStream::is_capturing` | `RbTorchAI::C10::Cuda::CUDAStream#is_capturing` |
| `c10::cuda::CUDAStream::operator Stream` | `RbTorchAI::C10::Cuda::CUDAStream#to_stream` |
| `c10::cuda::CUDAStream::operator cudaStream_t` | `RbTorchAI::C10::Cuda::CUDAStream#to_cuda_stream_t` |
| `c10::cuda::CUDAStream::operator!=` | `RbTorchAI::C10::Cuda::CUDAStream#!=` |
| `c10::cuda::CUDAStream::operator==` | `RbTorchAI::C10::Cuda::CUDAStream#==` |
| `c10::cuda::CUDAStream::pack3` | `RbTorchAI::C10::Cuda::CUDAStream#pack3` |
| `c10::cuda::CUDAStream::priority` | `RbTorchAI::C10::Cuda::CUDAStream#priority` |
| `c10::cuda::CUDAStream::priority_range` | `RbTorchAI::C10::Cuda::CUDAStream.priority_range` |
| `c10::cuda::CUDAStream::query` | `RbTorchAI::C10::Cuda::CUDAStream#query` |
| `c10::cuda::CUDAStream::stream` | `RbTorchAI::C10::Cuda::CUDAStream#stream` |
| `c10::cuda::CUDAStream::synchronize` | `RbTorchAI::C10::Cuda::CUDAStream#synchronize` |
| `c10::cuda::CUDAStream::unpack3` | `RbTorchAI::C10::Cuda::CUDAStream.unpack3` |
| `c10::cuda::CUDAStream::unwrap` | `RbTorchAI::C10::Cuda::CUDAStream#unwrap` |
| `c10::cuda::current_device` | `RbTorchAI::C10::Cuda.current_device` |
| `c10::cuda::getCurrentCUDAStream` | `RbTorchAI::C10::Cuda.get_current_cudastream` |
| `c10::cuda::getDefaultCUDAStream` | `RbTorchAI::C10::Cuda.get_default_cuda_stream` |
| `c10::cuda::getStreamFromExternal` | `RbTorchAI::C10::Cuda.get_stream_from_external` |
| `c10::cuda::getStreamFromPool` | `RbTorchAI::C10::Cuda.get_stream_from_pool` |
| `c10::cuda::setCurrentCUDAStream` | `RbTorchAI::C10::Cuda.set_current_cudastream` |
| `c10::xpu::XPUStream::XPUStream` | `RbTorchAI::C10::Xpu::XPUStream.new` |
| `c10::xpu::XPUStream::device` | `RbTorchAI::C10::Xpu::XPUStream#device` |
| `c10::xpu::XPUStream::device_index` | `RbTorchAI::C10::Xpu::XPUStream#device_index` |
| `c10::xpu::XPUStream::device_type` | `RbTorchAI::C10::Xpu::XPUStream#device_type` |
| `c10::xpu::XPUStream::id` | `RbTorchAI::C10::Xpu::XPUStream#id` |
| `c10::xpu::XPUStream::is_capturing` | `RbTorchAI::C10::Xpu::XPUStream#is_capturing` |
| `c10::xpu::XPUStream::operator Stream` | `RbTorchAI::C10::Xpu::XPUStream#to_stream` |
| `c10::xpu::XPUStream::operator sycl::queue&` | `RbTorchAI::C10::Xpu::XPUStream#to_sycl__queue_ref` |
| `c10::xpu::XPUStream::operator sycl::queue*` | `RbTorchAI::C10::Xpu::XPUStream#to_sycl__queue_ptr` |
| `c10::xpu::XPUStream::operator!=` | `RbTorchAI::C10::Xpu::XPUStream#!=` |
| `c10::xpu::XPUStream::operator==` | `RbTorchAI::C10::Xpu::XPUStream#==` |
| `c10::xpu::XPUStream::pack3` | `RbTorchAI::C10::Xpu::XPUStream#pack3` |
| `c10::xpu::XPUStream::priority` | `RbTorchAI::C10::Xpu::XPUStream#priority` |
| `c10::xpu::XPUStream::priority_range` | `RbTorchAI::C10::Xpu::XPUStream.priority_range` |
| `c10::xpu::XPUStream::query` | `RbTorchAI::C10::Xpu::XPUStream#query` |
| `c10::xpu::XPUStream::queue` | `RbTorchAI::C10::Xpu::XPUStream#queue` |
| `c10::xpu::XPUStream::synchronize` | `RbTorchAI::C10::Xpu::XPUStream#synchronize` |
| `c10::xpu::XPUStream::unpack3` | `RbTorchAI::C10::Xpu::XPUStream.unpack3` |
| `c10::xpu::XPUStream::unwrap` | `RbTorchAI::C10::Xpu::XPUStream#unwrap` |
| `c10::xpu::getCurrentXPUStream` | `RbTorchAI::C10::Xpu.get_current_xpustream` |
| `c10::xpu::getStreamFromPool` | `RbTorchAI::C10::Xpu.get_stream_from_pool` |
| `c10::xpu::setCurrentXPUStream` | `RbTorchAI::C10::Xpu.set_current_xpustream` |
| `c10::xpu::syncStreamsOnDevice` | `RbTorchAI::C10::Xpu.sync_streams_on_device` |
| `torch::cuda::device_count` | `RbTorchAI::Cuda.device_count` |
| `torch::load` | `RbTorchAI.load` |
| `torch::save` | `RbTorchAI.save` |
| `torch::serialize::InputArchive::InputArchive` | `RbTorchAI::Serialize::InputArchive.new` |
| `torch::serialize::InputArchive::keys` | `RbTorchAI::Serialize::InputArchive#keys` |
| `torch::serialize::InputArchive::load_from` | `RbTorchAI::Serialize::InputArchive#load_from` |
| `torch::serialize::InputArchive::operator()` | `RbTorchAI::Serialize::InputArchive#call` |
| `torch::serialize::InputArchive::operator=` | `RbTorchAI::Serialize::InputArchive#assign` |
| `torch::serialize::InputArchive::read` | `RbTorchAI::Serialize::InputArchive#read` |
| `torch::serialize::InputArchive::try_read` | `RbTorchAI::Serialize::InputArchive#try_read` |
| `torch::serialize::InputArchive::~InputArchive` | `RbTorchAI::Serialize::InputArchive#close` |
| `torch::serialize::OutputArchive::OutputArchive` | `RbTorchAI::Serialize::OutputArchive.new` |
| `torch::serialize::OutputArchive::compilation_unit` | `RbTorchAI::Serialize::OutputArchive#compilation_unit` |
| `torch::serialize::OutputArchive::operator()` | `RbTorchAI::Serialize::OutputArchive#call` |
| `torch::serialize::OutputArchive::operator=` | `RbTorchAI::Serialize::OutputArchive#assign` |
| `torch::serialize::OutputArchive::save_to` | `RbTorchAI::Serialize::OutputArchive#save_to` |
| `torch::serialize::OutputArchive::write` | `RbTorchAI::Serialize::OutputArchive#write` |
| `torch::xpu::device_count` | `RbTorchAI::Xpu.device_count` |
| `torch::xpu::is_available` | `RbTorchAI::Xpu.is_available` |
| `torch::xpu::manual_seed` | `RbTorchAI::Xpu.manual_seed` |
| `torch::xpu::manual_seed_all` | `RbTorchAI::Xpu.manual_seed_all` |
| `torch::xpu::synchronize` | `RbTorchAI::Xpu.synchronize` |

## 0.9 — Pozostałe API, rejestracja i ABI stabilne (0.9.0)

184 wpisy nazw, w tym 21 opcjonalnych konwersji CPython. [Zakres i ograniczenia](README.md#rejestracja-i-stable-w-090).

* Bezpośrednie wiązania obejmują rejestrację w dyspozytorze, specjalizacje
  OrderedDict i class_ oraz konstruktor i część metadanych torch::stable::Tensor.
* Operacje Stable korzystają w 2.8 z ATen, c10 i dyspozytora. Nie zapewnia to
  zgodności binarnej między wydaniami. Konwersje PyObject wymagają libtorch_python.
* Fabryki CppFunction i SymInt.reclaim są statyczne. Metody torch::class_ są instancyjne.
  Usunięte impl_UNBOXED korzysta z impl. Zakres szablonów i przeciążenia
  pozostają do sprawdzenia przed 2.0.

| PyTorch C++ | Ruby |
|---|---|
| `torch::CppFunction::CppFunction` | `RbTorchAI::CppFunction.new` |
| `torch::CppFunction::debug` | `RbTorchAI::CppFunction#debug` |
| `torch::CppFunction::makeFallthrough` | `RbTorchAI::CppFunction.make_fallthrough` |
| `torch::CppFunction::makeFromBoxedFunction` | `RbTorchAI::CppFunction.make_from_boxed_function` |
| `torch::CppFunction::makeFromBoxedFunctor` | `RbTorchAI::CppFunction.make_from_boxed_functor` |
| `torch::CppFunction::makeFromUnboxedFunction` | `RbTorchAI::CppFunction.make_from_unboxed_function` |
| `torch::CppFunction::operator=` | `RbTorchAI::CppFunction#assign` |
| `torch::CppFunction::~CppFunction` | `RbTorchAI::CppFunction#close` |
| `torch::Library::Library` | `RbTorchAI::Library.new` |
| `torch::Library::_resolve` | `RbTorchAI::Library#_resolve` |
| `torch::Library::class_` | `RbTorchAI::Library#class_` |
| `torch::Library::def` | `RbTorchAI::Library#def` |
| `torch::Library::fallback` | `RbTorchAI::Library#fallback` |
| `torch::Library::impl` | `RbTorchAI::Library#impl` |
| `torch::Library::impl_UNBOXED` | `RbTorchAI::Library#impl_unboxed` |
| `torch::Library::impl_abstract_pystub` | `RbTorchAI::Library#impl_abstract_pystub` |
| `torch::Library::operator=` | `RbTorchAI::Library#assign` |
| `torch::Library::reset` | `RbTorchAI::Library#reset` |
| `torch::Library::set_python_module` | `RbTorchAI::Library#set_python_module` |
| `torch::Library::~Library` | `RbTorchAI::Library#close` |
| `torch::OrderedDict::Item::Item` | `RbTorchAI::OrderedDict::Item.new` |
| `torch::OrderedDict::Item::key` | `RbTorchAI::OrderedDict::Item#key` |
| `torch::OrderedDict::Item::operator*` | `RbTorchAI::OrderedDict::Item#deref` |
| `torch::OrderedDict::Item::operator->` | `RbTorchAI::OrderedDict::Item#get` |
| `torch::OrderedDict::Item::pair` | `RbTorchAI::OrderedDict::Item#pair` |
| `torch::OrderedDict::Item::value` | `RbTorchAI::OrderedDict::Item#value` |
| `torch::OrderedDict::OrderedDict` | `RbTorchAI::OrderedDict.new` |
| `torch::OrderedDict::back` | `RbTorchAI::OrderedDict#back` |
| `torch::OrderedDict::begin` | `RbTorchAI::OrderedDict#begin` |
| `torch::OrderedDict::clear` | `RbTorchAI::OrderedDict#clear` |
| `torch::OrderedDict::contains` | `RbTorchAI::OrderedDict#contains` |
| `torch::OrderedDict::end` | `RbTorchAI::OrderedDict#end` |
| `torch::OrderedDict::erase` | `RbTorchAI::OrderedDict#erase` |
| `torch::OrderedDict::find` | `RbTorchAI::OrderedDict#find` |
| `torch::OrderedDict::front` | `RbTorchAI::OrderedDict#front` |
| `torch::OrderedDict::insert` | `RbTorchAI::OrderedDict#insert` |
| `torch::OrderedDict::is_empty` | `RbTorchAI::OrderedDict#is_empty` |
| `torch::OrderedDict::items` | `RbTorchAI::OrderedDict#items` |
| `torch::OrderedDict::key_description` | `RbTorchAI::OrderedDict#key_description` |
| `torch::OrderedDict::keys` | `RbTorchAI::OrderedDict#keys` |
| `torch::OrderedDict::operator=` | `RbTorchAI::OrderedDict#assign` |
| `torch::OrderedDict::operator==` | `RbTorchAI::OrderedDict#==` |
| `torch::OrderedDict::operator[]` | `RbTorchAI::OrderedDict#[]` |
| `torch::OrderedDict::pairs` | `RbTorchAI::OrderedDict#pairs` |
| `torch::OrderedDict::reserve` | `RbTorchAI::OrderedDict#reserve` |
| `torch::OrderedDict::size` | `RbTorchAI::OrderedDict#size` |
| `torch::OrderedDict::update` | `RbTorchAI::OrderedDict#update` |
| `torch::OrderedDict::values` | `RbTorchAI::OrderedDict#values` |
| `torch::OrderedDict::~OrderedDict` | `RbTorchAI::OrderedDict#close` |
| `torch::class_::_def_unboxed` | `RbTorchAI::Class_#_def_unboxed` |
| `torch::class_::class_` | `RbTorchAI::Class_.new` |
| `torch::class_::def` | `RbTorchAI::Class_#def` |
| `torch::class_::def_pickle` | `RbTorchAI::Class_#def_pickle` |
| `torch::class_::def_property` | `RbTorchAI::Class_#def_property` |
| `torch::class_::def_readonly` | `RbTorchAI::Class_#def_readonly` |
| `torch::class_::def_readwrite` | `RbTorchAI::Class_#def_readwrite` |
| `torch::class_::def_static` | `RbTorchAI::Class_#def_static` |
| `torch::stable::Device::Device` | `RbTorchAI::Stable::Device.new` |
| `torch::stable::Device::has_index` | `RbTorchAI::Stable::Device#has_index` |
| `torch::stable::Device::index` | `RbTorchAI::Stable::Device#index` |
| `torch::stable::Device::is_cpu` | `RbTorchAI::Stable::Device#is_cpu` |
| `torch::stable::Device::is_cuda` | `RbTorchAI::Stable::Device#is_cuda` |
| `torch::stable::Device::operator!=` | `RbTorchAI::Stable::Device#!=` |
| `torch::stable::Device::operator==` | `RbTorchAI::Stable::Device#==` |
| `torch::stable::Device::set_index` | `RbTorchAI::Stable::Device#set_index` |
| `torch::stable::Device::type` | `RbTorchAI::Stable::Device#type` |
| `torch::stable::Generator::Generator` | `RbTorchAI::Stable::Generator.new` |
| `torch::stable::Generator::device` | `RbTorchAI::Stable::Generator#device` |
| `torch::stable::Generator::get` | `RbTorchAI::Stable::Generator#get` |
| `torch::stable::SymInt::SymInt` | `RbTorchAI::Stable::SymInt.new` |
| `torch::stable::SymInt::guard_int` | `RbTorchAI::Stable::SymInt#guard_int` |
| `torch::stable::SymInt::maybe_as_int` | `RbTorchAI::Stable::SymInt#maybe_as_int` |
| `torch::stable::SymInt::operator=` | `RbTorchAI::Stable::SymInt#assign` |
| `torch::stable::SymInt::raw_word` | `RbTorchAI::Stable::SymInt#raw_word` |
| `torch::stable::SymInt::reclaim` | `RbTorchAI::Stable::SymInt.reclaim` |
| `torch::stable::SymInt::release` | `RbTorchAI::Stable::SymInt#release` |
| `torch::stable::SymInt::~SymInt` | `RbTorchAI::Stable::SymInt#close` |
| `torch::stable::Tensor::Tensor` | `RbTorchAI::Stable::Tensor.new` |
| `torch::stable::Tensor::const_data_ptr` | `RbTorchAI::Stable::Tensor#const_data_ptr` |
| `torch::stable::Tensor::data_ptr` | `RbTorchAI::Stable::Tensor#data_ptr` |
| `torch::stable::Tensor::defined` | `RbTorchAI::Stable::Tensor#defined` |
| `torch::stable::Tensor::device` | `RbTorchAI::Stable::Tensor#device` |
| `torch::stable::Tensor::dim` | `RbTorchAI::Stable::Tensor#dim` |
| `torch::stable::Tensor::element_size` | `RbTorchAI::Stable::Tensor#element_size` |
| `torch::stable::Tensor::get` | `RbTorchAI::Stable::Tensor#get` |
| `torch::stable::Tensor::get_device_index` | `RbTorchAI::Stable::Tensor#get_device_index` |
| `torch::stable::Tensor::has_storage` | `RbTorchAI::Stable::Tensor#has_storage` |
| `torch::stable::Tensor::is_conj` | `RbTorchAI::Stable::Tensor#is_conj` |
| `torch::stable::Tensor::is_contiguous` | `RbTorchAI::Stable::Tensor#is_contiguous` |
| `torch::stable::Tensor::is_cpu` | `RbTorchAI::Stable::Tensor#is_cpu` |
| `torch::stable::Tensor::is_cuda` | `RbTorchAI::Stable::Tensor#is_cuda` |
| `torch::stable::Tensor::is_inference` | `RbTorchAI::Stable::Tensor#is_inference` |
| `torch::stable::Tensor::is_neg` | `RbTorchAI::Stable::Tensor#is_neg` |
| `torch::stable::Tensor::layout` | `RbTorchAI::Stable::Tensor#layout` |
| `torch::stable::Tensor::mutable_data_ptr` | `RbTorchAI::Stable::Tensor#mutable_data_ptr` |
| `torch::stable::Tensor::numel` | `RbTorchAI::Stable::Tensor#numel` |
| `torch::stable::Tensor::scalar_type` | `RbTorchAI::Stable::Tensor#scalar_type` |
| `torch::stable::Tensor::set_requires_grad` | `RbTorchAI::Stable::Tensor#set_requires_grad` |
| `torch::stable::Tensor::size` | `RbTorchAI::Stable::Tensor#size` |
| `torch::stable::Tensor::sizes` | `RbTorchAI::Stable::Tensor#sizes` |
| `torch::stable::Tensor::storage_offset` | `RbTorchAI::Stable::Tensor#storage_offset` |
| `torch::stable::Tensor::stride` | `RbTorchAI::Stable::Tensor#stride` |
| `torch::stable::Tensor::strides` | `RbTorchAI::Stable::Tensor#strides` |
| `torch::stable::accelerator::Stream::Stream` | `RbTorchAI::Stable::Accelerator::Stream.new` |
| `torch::stable::accelerator::Stream::id` | `RbTorchAI::Stable::Accelerator::Stream#id` |
| `torch::stable::accelerator::Stream::nativeHandle` | `RbTorchAI::Stable::Accelerator::Stream#native_handle` |
| `torch::stable::accelerator::getCurrentCUDABlasHandle` | `RbTorchAI::Stable::Accelerator.get_current_cudablas_handle` |
| `torch::stable::accelerator::getCurrentDeviceIndex` | `RbTorchAI::Stable::Accelerator.get_current_device_index` |
| `torch::stable::add` | `RbTorchAI::Stable.add` |
| `torch::stable::all` | `RbTorchAI::Stable.all` |
| `torch::stable::amax` | `RbTorchAI::Stable.amax` |
| `torch::stable::bitwise_and` | `RbTorchAI::Stable.bitwise_and` |
| `torch::stable::bitwise_left_shift` | `RbTorchAI::Stable.bitwise_left_shift` |
| `torch::stable::bitwise_or` | `RbTorchAI::Stable.bitwise_or` |
| `torch::stable::bitwise_right_shift` | `RbTorchAI::Stable.bitwise_right_shift` |
| `torch::stable::bmm_out` | `RbTorchAI::Stable.bmm_out` |
| `torch::stable::bool_from_pyobject` | `RbTorchAI::Stable.bool_from_pyobject` |
| `torch::stable::bool_to_pyobject` | `RbTorchAI::Stable.bool_to_pyobject` |
| `torch::stable::call_dispatcher` | `RbTorchAI::Stable.call_dispatcher` |
| `torch::stable::clone` | `RbTorchAI::Stable.clone` |
| `torch::stable::contiguous` | `RbTorchAI::Stable.contiguous` |
| `torch::stable::copy_` | `RbTorchAI::Stable.copy_` |
| `torch::stable::cpu::get_cpu_capability` | `RbTorchAI::Stable::Cpu.get_cpu_capability` |
| `torch::stable::device_from_pyobject` | `RbTorchAI::Stable.device_from_pyobject` |
| `torch::stable::device_to_pyobject` | `RbTorchAI::Stable.device_to_pyobject` |
| `torch::stable::double_from_pyobject` | `RbTorchAI::Stable.double_from_pyobject` |
| `torch::stable::double_to_pyobject` | `RbTorchAI::Stable.double_to_pyobject` |
| `torch::stable::dtype_from_pyobject` | `RbTorchAI::Stable.dtype_from_pyobject` |
| `torch::stable::dtype_to_pyobject` | `RbTorchAI::Stable.dtype_to_pyobject` |
| `torch::stable::empty` | `RbTorchAI::Stable.empty` |
| `torch::stable::empty_like` | `RbTorchAI::Stable.empty_like` |
| `torch::stable::empty_strided` | `RbTorchAI::Stable.empty_strided` |
| `torch::stable::equal` | `RbTorchAI::Stable.equal` |
| `torch::stable::expand` | `RbTorchAI::Stable.expand` |
| `torch::stable::fill_` | `RbTorchAI::Stable.fill_` |
| `torch::stable::flatten` | `RbTorchAI::Stable.flatten` |
| `torch::stable::flip` | `RbTorchAI::Stable.flip` |
| `torch::stable::floor_divide` | `RbTorchAI::Stable.floor_divide` |
| `torch::stable::from_blob` | `RbTorchAI::Stable.from_blob` |
| `torch::stable::from_file` | `RbTorchAI::Stable.from_file` |
| `torch::stable::full` | `RbTorchAI::Stable.full` |
| `torch::stable::generator_from_pyobject` | `RbTorchAI::Stable.generator_from_pyobject` |
| `torch::stable::generator_to_pyobject` | `RbTorchAI::Stable.generator_to_pyobject` |
| `torch::stable::get_num_threads` | `RbTorchAI::Stable.get_num_threads` |
| `torch::stable::index_fill_` | `RbTorchAI::Stable.index_fill_` |
| `torch::stable::index_select` | `RbTorchAI::Stable.index_select` |
| `torch::stable::int64_from_pyobject` | `RbTorchAI::Stable.int64_from_pyobject` |
| `torch::stable::int64_to_pyobject` | `RbTorchAI::Stable.int64_to_pyobject` |
| `torch::stable::is_pinned` | `RbTorchAI::Stable.is_pinned` |
| `torch::stable::is_tensor_pyobject` | `RbTorchAI::Stable.is_tensor_pyobject` |
| `torch::stable::layout_from_pyobject` | `RbTorchAI::Stable.layout_from_pyobject` |
| `torch::stable::layout_to_pyobject` | `RbTorchAI::Stable.layout_to_pyobject` |
| `torch::stable::masked_select` | `RbTorchAI::Stable.masked_select` |
| `torch::stable::matmul` | `RbTorchAI::Stable.matmul` |
| `torch::stable::median` | `RbTorchAI::Stable.median` |
| `torch::stable::memory_format_from_pyobject` | `RbTorchAI::Stable.memory_format_from_pyobject` |
| `torch::stable::memory_format_to_pyobject` | `RbTorchAI::Stable.memory_format_to_pyobject` |
| `torch::stable::mm_out` | `RbTorchAI::Stable.mm_out` |
| `torch::stable::narrow` | `RbTorchAI::Stable.narrow` |
| `torch::stable::new_empty` | `RbTorchAI::Stable.new_empty` |
| `torch::stable::new_zeros` | `RbTorchAI::Stable.new_zeros` |
| `torch::stable::nonzero` | `RbTorchAI::Stable.nonzero` |
| `torch::stable::pad` | `RbTorchAI::Stable.pad` |
| `torch::stable::parallel_for` | `RbTorchAI::Stable.parallel_for` |
| `torch::stable::permute` | `RbTorchAI::Stable.permute` |
| `torch::stable::repeat_interleave` | `RbTorchAI::Stable.repeat_interleave` |
| `torch::stable::reshape` | `RbTorchAI::Stable.reshape` |
| `torch::stable::roll` | `RbTorchAI::Stable.roll` |
| `torch::stable::select` | `RbTorchAI::Stable.select` |
| `torch::stable::slice` | `RbTorchAI::Stable.slice` |
| `torch::stable::sort` | `RbTorchAI::Stable.sort` |
| `torch::stable::squeeze` | `RbTorchAI::Stable.squeeze` |
| `torch::stable::string_from_pyobject` | `RbTorchAI::Stable.string_from_pyobject` |
| `torch::stable::string_to_pyobject` | `RbTorchAI::Stable.string_to_pyobject` |
| `torch::stable::subtract` | `RbTorchAI::Stable.subtract` |
| `torch::stable::sum` | `RbTorchAI::Stable.sum` |
| `torch::stable::sum_out` | `RbTorchAI::Stable.sum_out` |
| `torch::stable::tensor_from_pyobject` | `RbTorchAI::Stable.tensor_from_pyobject` |
| `torch::stable::tensor_to_pyobject` | `RbTorchAI::Stable.tensor_to_pyobject` |
| `torch::stable::to` | `RbTorchAI::Stable.to` |
| `torch::stable::transpose` | `RbTorchAI::Stable.transpose` |
| `torch::stable::unsqueeze` | `RbTorchAI::Stable.unsqueeze` |
| `torch::stable::view` | `RbTorchAI::Stable.view` |
| `torch::stable::zero_` | `RbTorchAI::Stable.zero_` |

## 1.0 — Audyt sygnatur (1.0.0.pre.4)

Referencja LibTorch 2.8.0, Linux x86_64, CPU. [Tabela 216 mapowań](audit/bindings.tsv)
obejmuje funkcje FFT i specjalne, inicjalizację wag, obsługę gradientów,
sekwencji i tensorów zagnieżdżonych, metadane, generator CPU i Storage.

| Wynik prac | Liczba |
|---|---:|
| [Pozycje Clang AST](audit/libtorch-2.8.0-cpu.tsv) w wybranych nagłówkach i zależnościach | 18 022 |
| Pozycje z co najmniej jednym kandydatem Ruby według nazwy lub sygnatury | 7 004 |
| Pozycje bez automatycznego dopasowania | 11 018 |
| Przeciążenia porównane z C++ w nowych testach fft i special | 24 + 170 |
| [Deklaracje ATen ze schematem](audit/overloads.tsv) / z pasującą rejestracją | 6 134 / 4 629 |
| [Sygnatury fabryk z TensorOptions](audit/factories.tsv) / nazwy metod Ruby | 94 / 48 |
| Przeciążenia ATen porównane z C++ w pre.2 | 329 |
| Testy i asercje na CPU w pre.1 | 220 / 953 |
| Testy i asercje na CPU w pre.2 | 334 / 1 237 |
| [Sygnatury operatorów i metod Tensor w pre.3](audit/tensor_access.tsv) | 58 |
| [Wywołania w TensorBody.h](audit/tensor_overloads.tsv) / zgodne rejestracje dyspozytora | 835 / 767 |
| Porównania metod i operatorów z C++ w pre.3 | 207 + 31 |
| Testy i asercje na CPU w pre.3 | 249 / 855 |
| [Mapowania w pre.4](audit/inputs.tsv) z opisem ograniczeń | 29 |
| Fabryka tensorów / operatory z lewym skalarem / TorchScript / CUDA | 1 / 14 / 9 / 5 |
| Testy i asercje na CPU w pre.4 | 25 / 86 |
| Dodatkowe deklaracje w nagłówkach [CUDA](audit/cuda-delta.tsv) / [XPU](audit/xpu-delta.tsv) | 69 / 37 |

**Wynik audytu 1.0 jest częściowy.** Zakres publicznych sygnatur wymaga
klasyfikacji, uzupełnienia bindingów i dowodów zgodności. Inwentarz zawiera
również elementy wewnętrzne. Nie wyliczamy z niego procentu pokrycia.
W pre.2 rozszerzenia CUDA 12.6 i XPU z oneAPI 2025.1 zbudowano i załadowano na Linuksie.
Oba zgłosiły brak urządzeń, więc zakończono testy przed obliczeniami na GPU.
Pozostaje weryfikacja pozostałych konfiguracji i działania na sprzęcie.
[Procedura i kryteria zamknięcia](audit/README.md).

## 1.1 — Natywna kompilacja na Windows x64 (1.1.0)

Wariant CPU wykorzystuje CRuby 3.4.11 x64-mswin64_140, MSVC v143 i LibTorch 2.8.0 Release.
Zakres API pochodzi z 1.0.0.pre.4. Dalszą weryfikację obejmuje plan 1.2–2.0.
Konfigurację narzędzi sprawdzają 4 testy z 19 asercjami.
[CI na Windows Server 2022](https://github.com/InzLukaszFuszara/RbTorch_AI/actions/runs/49186215433)
potwierdziło kompilację i instalację 1.1.0.pre.1. Test spoza repozytorium
wykonał 6 asercji bez błędów i pominięć. Wydanie 1.1.0 zachowuje ten kod natywny.

### Kryteria odbioru

- [x] Udokumentować zgodne pod względem ABI wersje Ruby, kompilatora C++ i LibTorch.
- [x] Dostosować `extconf.rb` do kompilacji i linkowania na Windows oraz zapewnić ładowanie bibliotek DLL.
- [x] Zweryfikować w CI na Windows x64 budowę paczki przez `gem build`, kompilację rozszerzenia
  podczas `gem install --local` i wykonanie testów na zainstalowanym gemie.
- [x] Uzupełnić [BUILDING_WINDOWS.md](BUILDING_WINDOWS.md) o sprawdzone polecenia PowerShell
  oraz diagnostykę błędów kompilacji i ładowania DLL.

## Plan pokrycia API

### Punkt wyjścia po 1.1

[Inwentarz CPU](audit/libtorch-2.8.0-cpu.tsv) zawiera **18 022 deklaracje**.
Dla 7 004 wskazano co najmniej jednego kandydata Ruby. Każdy z nich nadal
wymaga sprawdzenia na poziomie przeciążenia. Pozostałe **11 018** wierszy
podzielono poniżej według pola `header` dla `ruby_candidates = -`.
Ścieżki są względne wobec katalogu include. Skrót `frontend/` oznacza
`torch/csrc/api/include/torch/`.

| Etap | Nagłówki do przeglądu | Wiersze bez dopasowania |
|---|---|---:|
| 1.3 | `c10/` | 2 147 |
| 1.4 | `ATen/` | 4 494 |
| 1.5 | `torch/csrc/autograd/` | 432 |
| 1.6 | `frontend/nn/` | 1 860 |
| 1.7 | `frontend/optim/` i `frontend/data/` | 290 + 68 |
| 1.8 | `torch/csrc/jit/`, `frontend/serialize/` i `frontend/serialize.h` | 1 278 + 4 |
| 1.9 | Wszystkie pozostałe nagłówki CPU | 445 |
| **Razem** | **Każdy wiersz CPU przypisano raz** | **11 018** |

To liczby do przeglądu. Część pozycji to duplikaty lub szczegóły implementacji.
Po ustaleniu właściciela można przenieść pozycję między etapami, zachowując
jej identyfikator. Przykładowo `c10::IValue` występuje w nagłówkach ATen,
ale konwersje wartości należą do 1.3. [CUDA](audit/cuda-delta.tsv) i
[XPU](audit/xpu-delta.tsv) dodają odpowiednio 69 i 37 deklaracji względem CPU.
Ich zakresy mogą się przecinać. Nie dodajemy tych liczb wprost do mianownika.

### 1.2 — Ustalenie zakresu

[Raport 1.2.0](audit/README.md#wersja-120) obejmuje [18 749 publicznych sygnatur](audit/scope.tsv) po deduplikacji. [Podział na etapy i profile](audit/scope-summary.tsv) wskazuje 7058 kandydatów Ruby oraz 730 powiązań z przypadkami CPU. Pozostają osobne konfiguracje NCCL, Gloo, MPI oraz inne platformy.

- [x] Porównać nagłówki [LibTorch 2.8.0](https://github.com/pytorch/pytorch/tree/v2.8.0)
  z dokumentacją C++, eksportowanymi symbolami i schematami dyspozytora.
  Sprawdzić również nagłówki pominięte przez dotychczasową jednostkę Clang.
- [ ] Oddzielnie zinwentaryzować Linux CPU, Windows x64 CPU, CUDA, XPU,
  integrację CPython oraz pozostałe publiczne konfiguracje wydania, w tym
  rozproszone API i backendy zależne od platformy. Zapisać wersje i flagi kompilacji.
- [x] Każdej deklaracji przypisać status publiczna, wewnętrzna, duplikat
  albo do wyjaśnienia. Uzasadnić wyłączenia źródłem. Dla duplikatu wskazać
  wpis główny. Zachować odrębne przeciążenia, kwalifikatory i publiczne
  specjalizacje szablonów. Uzgodnić obsługiwane typy dla szablonów otwartych.
- [ ] Zapisać dla publicznych pozycji pełną sygnaturę, nagłówek, konfiguracje,
  wersję docelową, metodę Ruby, ograniczenia i odnośnik do dowodu zgodności.
  Ująć też brakujące mapowania i częściowo obsługiwane metody.

**Warunek odbioru** — każda deklaracja ma decyzję i właściciela. Liczba nierozstrzygniętych
pozycji wynosi zero. Raport podaje liczbę publicznych sygnatur dla każdego
obszaru i konfiguracji oraz ich sumę po usunięciu duplikatów.

### 1.3 — Typy c10 i pamięć

[1283 pary nazw C++ → Ruby](audit/c10-1.3.tsv) obejmują 3638 sygnatur etapu 1.3.
[Rejestr przeciążeń](audit/c10-overloads.tsv) zawiera 3638 kandydatów i 0 propozycji.
Status candidate potwierdza przypisanie interfejsu. Zgodność zachowania wymaga odrębnych testów.

| Zestaw | Kandydaci | Zakres |
| --- | ---: | --- |
| [Pierwszy tysiąc](audit/c10-matches.tsv) | 1000 | Powiązania i adaptery |
| [Drugi tysiąc](audit/c10-more.tsv) | 1000 | 537 natywnych i 463 adaptery |
| [Ostatnie deklaracje](audit/c10-remaining.tsv) | 368 | 234 natywne i 134 adaptery |
| Wcześniejsze dopasowania | 1270 | Typy, konwersje i zarządzanie czasem życia |

Dla 71 destruktorów przypisano operacje zarządzania czasem życia. Zamknięcie
uchwytu pożyczonego pozostawia właściciela po stronie LibTorch.

Wiersz tabeli oznacza deklarację w inwentarzu. Specjalizacje szablonu mogą mieć identyczny zapis typu.
Dodatkowe tabele obejmują [317 sygnatur liczbowych](audit/numbers.tsv), [203 sygnatury typów i kolekcji](audit/value-types.tsv) oraz [82 sygnatury metadanych i kluczy](audit/tensor-impl.tsv), w tym jedną z ATen.
[Konstruktory](audit/constructors.tsv) zawierają 8 dopasowań dla Scalar, ArrayRef i OptionalArrayRef.

- [x] Wdrożyć [500 wcześniejszych propozycji](audit/c10-implemented.tsv) w zakresie opisanym w kolumnie scope.
  Obejmują 266 powiązań natywnych i 234 adaptery. Łącznie prowadzą do 299 metod Ruby.
- [x] Udostępnić [kolejne 500 sygnatur](audit/c10-implemented-2.tsv) przez 379 metod Ruby.
  Zakres obejmuje pamięć CPU, metadane TensorImpl, wywołania ze stosem IValue, typy i diagnostykę.
  379 wpisów wskazuje powiązania natywne, 121 wskazuje adaptery.
- [x] Dodać [394 dopasowania](audit/c10-implemented-3.tsv) przez 322 metody Ruby, w tym 248 wpisów natywnych i 146 adapterów.
- [x] Udostępnić [ostatnie 37 deklaracji](audit/c10-implemented-4.tsv) w zakresie kolumny scope.
  Obejmują 27 wpisów natywnych i 10 adapterów przez 34 metody Ruby.
- [x] Przypisać nazwy Ruby wszystkim 3638 sygnaturom c10 w inwentarzu 1.3.
- [x] Udostępnić statystyki alokatora, CRC64, kontrolę przepełnień i diagnostykę podtypów.
- [x] Porównać 282 przeciążenia operatorów z wynikami C++ na CPU.
- [x] Dodać deskryptory typów, jawnie typowane listy i słowniki oraz odróżnić współdzielenie danych od kopiowania.

- [x] Udostępnić konwersje Scalar, stałe SymInt, SymFloat i SymBool, opcje
  fabryk, odczyt liczby referencji Storage i urządzenia Generator.
- [x] Dodać IValue dla skalarów, tensorów, urządzeń, strumieni, pamięci,
  generatorów i zagnieżdżonych Array, Hash oraz krotek.
- [x] Dodać stałe węzły i nieregularne wymiary, opcjonalne tensory i format pamięci.
- [x] Dodać [108 dopasowań](audit/lifetime.tsv) dla operacji symbolicznych, Future,
  słabych referencji Storage i IValue, w tym deepcopy bez jawnej tablicy memoizacji.
- [x] Udostępnić odczyt rejestru operatorów, argumentów, schematów i aliasów ([100 sygnatur](audit/registry.tsv)).
- [x] Dodać TupleElements, ConstantString, krotki z deskryptorem i przypisania SymInt ([31 sygnatur](audit/tuple.tsv)).
- [x] Dodać pozycyjne operacje na List, rozpoznawanie cykli przez Future i konwersje kodów enum z IValue.
- [x] Udostępnić StringView, SmallVector dla int64_t, Complex dla double,
  operacje bitowe LLVM, Bitset, QualifiedName, odczyt kształtów i AutogradState.
- [x] Dodać WeakIValue, jawne kończenie Await i odczyt domyślnych metadanych TensorImpl.
- [x] Przypisać interfejsy wszystkim propozycjom, w tym przeciążeniom TensorImpl,
  ClassType, StorageImpl, IValue i SymbolicShapeMeta.
- [x] Udostępnić specjalizacje Scalar, SymInt, SymFloat, SymBool, Device, Stream,
  Storage, TensorOptions, ArrayRef, wartości opcjonalnych i generatorów.
  Zakres opisują testy types_test.rb, c10_values_test.rb i factory_options_test.rb.
- [x] Obsłużyć IValue, listy, słowniki, krotki i konwersje zagnieżdżone.
  Przypadki aliasów, GC i wyjątków obejmują value_types_test.rb,
  c10_optional_list_test.rb, c10_values_test.rb i final_c10_test.rb.
- [x] Porównać 194 różne przypadki graniczne z [programem C++](tools/c10_boundary_reference.cpp).
- [x] Wykonać pełny przebieg 78 plików testów z wzorcami C++ LibTorch 2.8.0 CPU.
  Testy i generatory czytają ROADMAP.md oraz tabele audytu jako UTF-8, także w locale C.
  Test metod Tensor wymaga nazw z 0.3 i rejestracji późniejszych metod w ROADMAP.md lub audit/*.tsv.
- [ ] Potwierdzić zgodność każdego przeciążenia z LibTorch, w tym warianty
  SymNode, IValue i TensorOptions poza sprawdzonymi specjalizacjami.
  [c10-verification.tsv](audit/c10-verification.tsv) przypisuje każdemu z 3638 ID dowód: 441 ID porównanych z C++
  jedno po drugim (operatory liczb c10, funkcje enumów c10), 394 nazw porównanych z C++, 366 ścieżek wspólnych
  z porównanymi, 585 wywołanych w testach, 408 wspólnych z testowanymi. 1444 ID nie ma jeszcze dowodu zachowania.
- [x] Porównać 61 funkcji c10 z argumentami enumów dla całych dziedzin argumentów (33793 wywołania,
  [tools/c10_verify.py](tools/c10_verify.py), test/c10_verify_test.rb). Ruby przyjmuje teraz to, co C++:
  `nil` jako ScalarType::Undefined, klucze aliasów i Undefined w funkcjach zbiorów kluczy, BackendComponent
  InvalidBit, nazwy Backend w `format_value('backend', ...)` oraz DeviceType `:metal`.
- [x] Udostępnić przeciążenia c10 z parametrem float przez `RbTorchAI::C10::Float32`
  (`Half.new(6) / Float32.new(2.25)` liczy w pojedynczej precyzji jak C++; Float Ruby wybiera double).
  Integer powyżej INT64_MAX wybiera przeciążenia SymInt z uint64_t. Porównano 142 kolejne operatory
  liczb z [programem C++](tools/c10_numbers.py) (float, uint32_t, uint64_t, `float &operator+=`).

**Warunek odbioru** — dla każdego publicznego wariantu konwersja w obie strony zachowuje
typ i wartość. Testy obejmują wartości graniczne, brak wartości, aliasy oraz GC.

### 1.4 — ATen i Tensor

[Rejestr 1.4](audit/aten-overloads.tsv) obejmuje 8819 publicznych sygnatur z zamrożonego zakresu 1.2.
Tabela z punktu wyjścia liczyła 4494 wiersze ATen bez kandydata przed deduplikacją.
Po scaleniu profili i przypisaniu etapów w 1.2 bez kandydata pozostało 2961 ID.
Status candidate oznacza przypisanie interfejsu Ruby. Zgodność zachowania sprawdzają osobne testy.

| Partia | ID | Zakres |
| --- | ---: | --- |
| [Pierwsza](audit/aten-implemented.tsv) | 500 | Operatory ATen przez dyspozytor |
| [Druga](audit/aten-implemented-2.tsv) | 500 | Operatory ATen przez dyspozytor |
| [Trzecia](audit/aten-implemented-3.tsv) | 554 | Operatory ATen, metody Tensor i szablony at::symint |
| [Czwarta](audit/aten-implemented-4.tsv) | 302 | 272 funkcje meta jąder strukturalnych i 30 setterów precompute_out |
| [Piąta](audit/aten-implemented-5.tsv) | 234 | Context, wątki, wersje, metody Tensor i funkcje wolne bez schematu |
| [Szósta](audit/aten-implemented-6.tsv) | 186 | TensorIterator, TensorGeometry, DeprecatedTypeProperties, CPUGeneratorImpl i expand_* |
| [Siódma](audit/aten-implemented-7.tsv) | 325 | Dimname, wyliczenia, strażniki, RecordFunction, indeksowanie, NamedTensorMeta i TensorArg |
| [Ósma](audit/aten-implemented-8.tsv) | 13 | Generator, OperandInfo, Quantizer, NamedTensorMeta i funkcje z nowymi typami |
| [Dziewiąta](audit/aten-implemented-9.tsv) | 347 | Operatory, destruktory, szablony, akcesory, TensorMaker, fabryki torch:: i wywołania zwrotne |

- [x] Udostępnić 1554 przeciążenia ze schematem dyspozytora. Funkcje at:: trafiają do `RbTorchAI`,
  metody do `RbTorchAI::Tensor`, a szablony at::symint do `RbTorchAI::Symint`.
  Warianty _out przyjmują wyjścia na początku, _outf w kolejności schematu.
- [x] Porównać 702 przypadki z [programem C++](tools/aten_ops_reference.py) o typach z inwentarza.
  Zgadza się 406 wyników i 291 błędów LibTorch. Jedno wywołanie zwraca tensor bez kroków,
  a 4 przypadki kończą proces w C++.
- [x] Udostępnić funkcje at::meta::structured_*::meta jako `RbTorchAI::Meta::<Klasa>#meta`.
  Wyjścia zapisane przez set_output_* trafiają do `#outputs`. Pola precompute_out zwraca
  `PrecomputeOut`, którego settery tworzą kopię i odrzucają ponowne ustawienie pola.
- [x] Porównać 229 wywołań meta z bezpośrednim wywołaniem C++ ([program](tools/aten_meta_reference.py)).
  Zgadza się typ, kształt i kroki 189 zestawów wyjść oraz 40 błędów.
- [x] Udostępnić 93 metody `RbTorchAI::Context` z `RbTorchAI.global_context` lub `Context.new`,
  funkcje wątków i wersji, 32 metody Tensor oraz funkcje wolne ATen ([234 ID](audit/aten-implemented-5.tsv)).
  at::tensor zwraca tensor 1-D, więc trafia do `RbTorchAI::ATen.tensor`, a `RbTorchAI.tensor` pozostaje torch::tensor.
- [x] Porównać 47 wyników z [programem C++](tools/aten_simple_reference.cpp), w tym konfigurację, wersje bibliotek i stan Context.
- [x] Udostępnić obiekty TensorIterator, TensorIteratorConfig, TensorGeometry, DeprecatedTypeProperties,
  CPUGeneratorImpl i OperandInfo oraz funkcje expand_* zwracające MaybeOwned ([186 ID](audit/aten-implemented-6.tsv)).
- [x] Porównać 48 wyników z [programem C++](tools/aten_classes_reference.cpp).
- [x] Udostępnić 34 kolejne klasy ATen i typy Generator, Stream, Storage, Dimname, Half, complex
  oraz wyliczenia QEngine, MemOverlap i SDPBackend ([325 ID](audit/aten-implemented-7.tsv)).
  Konstruktory przechowują przekształcone argumenty, więc wskaźniki i referencje C++ pozostają ważne.
  Siedem funkcji bez eksportowanego symbolu w libtorch_cpu.so odtworzono według źródeł LibTorch 2.8.0.
- [x] Porównać 49 wyników z [programem C++](tools/aten_types_reference.cpp).
- [x] Udostępnić pozostałe 360 deklaracji ([13 ID](audit/aten-implemented-8.tsv) i [347 ID](audit/aten-implemented-9.tsv),
  297 natywnych i 50 adapterów). [Rejestr](audit/aten-overloads.tsv) ma 8819/8819 kandydatów,
  a [lista otwartych](audit/aten-open.tsv) jest pusta. Operatory mają nazwy z etapu c10
  (`assign`, `deref`, `get`, `to_bool`, `increment`, `add!`…`bit_xor!`, `assign_values`), destruktory `close`.
  Szablony przyjmują typ jako argument (dtype, `CPUGeneratorImpl`), at::tensor ma `ATen.tensor_of(typ, wartości)`.
  Przeciążenia z `Tensor &&` usunięte w C++ (`= delete`) wskazują wariant `const Tensor &`.
  Fabryki torch:: przyjmują `requires_grad` i TensorOptions, `TensorMaker` ma wszystkie settery.
  Wywołania zwrotne z wątków LibTorch (RecordFunctionCallback, deleter, context) czekają na `RbTorchAI.poll_callbacks`.
- [x] Porównać 28 wyników z [programem C++](tools/aten_rest_reference.cpp) oraz sprawdzić widoczność
  wszystkich 360 ścieżek Ruby i zachowanie wywołań zwrotnych, akcesorów i pętli TensorIterator.

- [x] Porównać z programem C++ 7363 ID ze schematem lub typowaną deklaracją ([tabela](audit/aten-verification.tsv)).
  Zgadza się 6043 wyników z wartościami, 149 z metadanymi i 454 błędy wszystkich wariantów danych,
  a 716 ID LibTorch CPU odrzuca dla każdych danych (status unavailable); 0 rozbieżności.
  Prawidłowe dane wejściowe pochodzą z próbek OpInfo/ModuleInfo PyTorch 2.8.0 ([aten-samples.json](audit/aten-samples.json)).
  Dyspozytor wybiera ten sam schemat co C++ w 6949 przypadkach.
  Poprawki: wybór przeciążenia z najmniejszą liczbą domyślnych argumentów, puste TensorOptions jako None,
  TensorOptions w metodach Tensor, Dimname jako nazwa lub Symbol, resize_out zwraca self.
- [ ] Dostarczyć dane, które nie kończą się błędem, dla 454 ID ze statusem error (głównie tensory
  kwantowane i rzadkie, nazwane wymiary) oraz dowody zachowania dla 725 ID bez nich
  w [aten-verification-other.tsv](audit/aten-verification-other.tsv).

- [ ] Rozliczyć [funkcje wolne](audit/overloads.tsv), [metody](audit/tensor_overloads.tsv),
  [fabryki](audit/factories.tsv) i [operatory](audit/tensor_access.tsv).
  Sprawdzić również ręcznie rejestrowane metody, domyślne argumenty i indeksowanie.
- [ ] Uzupełnić warianty funkcyjne, mutujące, out, outf i symboliczne,
  operacje na widokach, tensorach rzadkich, kwantowanych i zagnieżdżonych,
  algebrę liniową, FFT, funkcje specjalne i losowanie.

**Warunek odbioru** — każde publiczne przeciążenie ma porównanie z właściwym wywołaniem C++.
Zgadzają się wartości, typ, kształt, kroki, urządzenie, mutacja oraz współdzielenie pamięci.

### 1.5 — Autograd

[Manifest 1.5](audit/autograd-implemented.tsv) przypisuje ścieżkę Ruby każdemu z 431 publicznych ID etapu
(428 wiązań natywnych i 3 adaptery), a [lista otwartych](audit/autograd-open.tsv) jest pusta.
Zakres to torch::autograd z nagłówków variable.h, function.h, custom_function.h, graph_task.h, input_metadata.h,
forward_grad.h, saved_variable.h, hooków i anomaly_mode.h, profiler_kineto.h i profiler_legacy.h oraz
`Tensor#backward`, `#register_hook` i `#remove_hook`. Klasy są w `RbTorchAI::Autograd`, profiler w `Autograd::Profiler`.

- [x] Domknąć backward, grad, Function, kontekst, zapisane tensory, hooki
  i ich usuwanie, pochodne wyższych rzędów, tryby gradientu i inferencji.
  `Autograd::Function` to klasa Ruby z `self.forward(ctx, inputs)` i `self.backward(ctx, grads)` (CppNode<RubyFunction>).
  Węzły (`Node`, `TraceableFunction`, `CppNode`) mają jeden obiekt Ruby na węzeł; podklasy Ruby definiują `apply`.
  Hooki węzłów, tensorów, zapisanych tensorów i akumulacji przyjmują Proc lub blok.
  Tryby gradientu, inferencji, anomalii, NodeGuard i GraphTaskGuard działają jako bloki i przywracają stan po wyjątku.
  Funkcje bez eksportu w libtorch_cpu.so ( GraphTask, GraphTaskGuard, NodeGuard, ChainedViewFunc,
  CppFunction*PreHook, DelayWarningHandler, InputBuffer::variables, TypeAndSize::zeros) odtworzono według źródeł 2.8.0;
  GraphTaskGuard i NodeGuard mają własny stan wątku, który `get_current_*` czytają przed stanem LibTorch.
  Scatter i Gather wymagają kompilacji CUDA.
- [x] Porównać 54 przypadki z [programem C++](tools/autograd_reference.cpp) ([wyniki](audit/autograd-reference.tsv)):
  gradienty 1–3 rzędu, akumulacja, retain_graph, inputs, hooki (kolejność, usunięcie, zmiana kształtu),
  funkcje własne (needs_input_grad, mark_dirty, mark_non_differentiable, set_materialize_grads, podwójny backward),
  tryby i błędy (wersje, in-place na liściu i widokach, inferencja, anomalie NaN), forward AD, SavedVariable,
  InputMetadata, Edge, CreationMeta i tryb fallback. Zgadza się 54/54 wyników i komunikatów błędów.
- [x] Sprawdzić zwalnianie grafu, wyjątki w blokach Ruby oraz współpracę z GVL.
  Silnik działa bez GVL, a callbacki Ruby odzyskują go w wątku silnika; wyjątek Ruby przechodzi przez silnik
  i wraca jako ten sam obiekt (klasa i komunikat). Obiekty Ruby trzymane przez C++ są w rejestrze,
  a destruktory C++ tylko kolejkują zwolnienie. Test sprawdza wątek Ruby działający podczas backward,
  4 wątki z hookami Ruby, przywrócenie trybów po wyjątku i brak wywołań usuniętych hooków.
  `RbTorchAI.tensor` zwraca teraz nowy tensor jak at::tensor, a nie widok bufora (różnica w błędach in-place).
- [x] Rozwiązać cykl Proc–tensor: Proc hooka, który zamyka tensor lub węzeł, na którym wisi, jest
  zwalniany przez GC bez `remove_hook`. Rejestr callbacków nie jest już Hash-korzeniem, tylko obiektem
  z własną funkcją mark (gvl.hpp). Proc zakotwiczony na TensorImpl i grad_fn (`Tensor#register_hook`,
  `VariableHooks#_register_hook`) lub na węźle (`Node#add_pre_hook`, `#add_post_hook`,
  `#add_tensor_pre_hook`, `#add_retains_grad_hook`) jest korzeniem tylko wtedy, gdy C++ trzyma kotwicę
  poza obiektami Ruby. GC liczy referencje z obiektów Ruby i znanych krawędzi C++ (grad_fn, next_edges,
  AccumulateGrad, baza widoku), więc zwalnia także cykl przez graf, np. blok zamykający wynik po backward.
  Inaczej Proc oznaczają obiekty Ruby, które do kotwicy docierają, jak tp_traverse w PyTorch. Hook działa
  dalej, dopóki graf trzyma tensor lub węzeł ([test](test/autograd_hook_cycle_test.rb), także pod GC.stress).
  Ograniczenia: tensory zapisane w grafie przed backward (SavedVariable) i inni właściciele C++ liczą się
  jako trzymanie przez C++, więc Proc zamykający taki graf żyje do backward, `remove_hook` lub zwolnienia
  grafu; hooki pack/unpack zapisanych tensorów nie są zakotwiczone. Pełny GC przy hooku i grafie
  3000 węzłów trwa ok. 11 ms zamiast 2,5 ms.

**Warunek odbioru** — dla każdego wariantu zgadzają się gradienty, stan grafu i błędy.
Po wyjątku przywracany jest poprzedni tryb, a usunięty hook nie jest wywoływany.

### 1.6 — Sieci neuronowe

[Manifest 1.6](audit/nn-implemented.tsv) przypisuje ścieżkę Ruby każdemu z 2539 publicznych ID etapu
(2432 wiązania natywne i 107 adapterów), a [lista otwartych](audit/nn-open.tsv) jest pusta.
Rodziny szablonów (np. `ConvNdImpl`, `AdaptiveAvgPoolOptions<…>`) wskazują pierwszą konkretną klasę.

- [x] Zweryfikować konstruktory, klasy Options, gettery i settery, wartości
  domyślne, moduły, kontenery, funkcje functional, inicjalizację oraz utils.
  139 klas Options jest natywnych ([generator](tools/nn_options.py), [opis pól](audit/nn-options.json)):
  `new` z argumentami konstruktora C++ i słowami kluczowymi pól, getter zwraca kopię pola, setter `pole(v)` zwraca
  self, a `pole=` ustawia wartość; `to_h`, `dup` i `fields`. 69 aliasów C++ (np. `Functional::ReLUFuncOptions`,
  `BatchNorm1dOptions`) to stałe Ruby wskazujące tę samą klasę. Nazwy kolidujące z metodami Object mają
  przyrostek `_` (`freeze_`). Pola std::function przyjmują Proc lub blok, a zwracają `Nn::OptionsFunction`.
  Moduły przyjmują obiekt opcji w `new` i zwracają go przez `#options`; funkcje functional przyjmują obiekt
  FuncOptions zamiast słów kluczowych. `layer_options.rb` zastąpiły natywne klasy.
  Kontenery `ModuleListImpl`, `ModuleDictImpl`, `Sequential` (także z nazwami), `AnyModule`/`AnyValue`,
  `NamedAnyModule`, `ParameterList`/`ParameterDict` mają metody C++ (`push_back`, `extend`, `insert`, `[]`, `at`, `ptr`,
  `begin`/`end`). Dodano `reset_running_stats`, `reset_parameters`, `AdaptiveLogSoftmaxWithLoss#log_prob`/`#predict`,
  `Nn::Parallel.replicate`/`data_parallel`/`parallel_apply`, `Init._calculate_fan_in_and_fan_out`,
  `Utils._check_param_device` oraz archiwa w `save`/`load`. Nowe funkcje functional:
  `RbTorchAI::Nn::Functional._interp_output_size`, `RbTorchAI::Nn::Functional._smooth_l1_loss`,
  `RbTorchAI::Nn::Functional._unpool_output_size`, `RbTorchAI::Nn::Functional.adaptive_max_pool1d_with_indices`,
  `RbTorchAI::Nn::Functional.adaptive_max_pool2d_with_indices`, `RbTorchAI::Nn::Functional.adaptive_max_pool3d_with_indices`,
  `RbTorchAI::Nn::Functional.fractional_max_pool2d_with_indices`, `RbTorchAI::Nn::Functional.fractional_max_pool3d_with_indices`,
  `RbTorchAI::Nn::Functional.multi_head_attention_forward` i `RbTorchAI::Nn::Functional.smooth_l1_loss_beta`.
  Funkcje bez eksportu w libtorch_cpu.so (`CrossMapLRN2d` forward/backward, `parallel::replicate`, `ReduceAdd`,
  `replicate_grad_edges`, warianty `*_with_indices`, `_interp_output_size`, `_unpool_output_size`) odtworzono według
  źródeł 2.8.0 w ext/rbtorch_ai/nn_extras.cpp.
- [x] Porównać forward i backward, tryby train i eval, klonowanie,
  rejestrację parametrów, buforów i podmodułów oraz przenoszenie między urządzeniami.
  [Program C++](tools/nn_reference.cpp) z [generatora](tools/nn_reference.py) daje 316 przypadków
  ([wyniki](audit/nn-reference.tsv)): wartości domyślne i settery 139 klas Options, 132 moduły
  (pretty_print, parametry, forward, gradienty wejść i parametrów, forward w eval bez gradientu, clone, kopia float64),
  33 wywołania functional z obiektem opcji oraz kontenery, rejestracja parametrów i buforów, tryby, init,
  clip_grad i parameters_to_vector, rnn utils, błędy, `Functional` jako moduł, `from_pretrained` i archiwum.
  Zgadza się 316/316 wyników przy tych samych ziarnach, wagach i danych. Na CPU przenoszenie sprawdza zmiana dtype;
  przenoszenie na CUDA wymaga kompilacji CUDA.

**Warunek odbioru** — każdy publiczny wariant opcji działa z właściwym modułem lub funkcją.
Porównania wykorzystują te same wagi, dane wejściowe i tryb wykonania.

### 1.7 — Trening i dane

[Manifest 1.7](audit/training-implemented.tsv) przypisuje ścieżkę Ruby każdemu z 565 publicznych ID etapu
(411 wiązań natywnych i 154 adaptery), a [lista otwartych](audit/training-open.tsv) jest pusta.
Adaptery to potok danych w Ruby (zbiory, DataLoader, iteratory, przekształcenia z blokami),
który zgodnie z zasadą 0.7 czyta partie w wątkach Ruby.

- [x] Uzupełnić optymalizatory, grupy parametrów, opcje i stan, harmonogramy
  uczenia, zbiory danych, transformacje, samplery, iteratory i DataLoader.
  12 klas Options i ParamState jest natywnych ([generator](tools/optim_options.py), [opis pól](audit/optim-options.json)):
  `new(lr = domyślne C++, **pola)`, getter, setter `pole(v)` zwracający self, `pole=`, `to_h`, `fields`, `clone`/`dup`,
  `serialize(archiwum)`. `Optimizer#defaults`, opcje grup i `Optimizer#state` zwracają widoki obiektów C++
  (`SGDOptions`, `AdamParamState`, ...), więc zmiana pola zmienia optymalizator jak referencja C++.
  Optymalizatory przyjmują obiekt opcji, `lr` albo słowa kluczowe pól; domyślne wartości pochodzą z nagłówków
  (np. `AdamW` ma `weight_decay` 0.01). `save`/`load` optymalizatorów, samplerów i ChunkDataset przyjmują archiwum
  albo ścieżkę; `OutputArchive#<<` i `InputArchive#>>` działają dla nich jak `operator<<`/`operator>>`.
  `Optim.serialize` zapisuje i czyta int64, listę int64 i bufory; funkcje dla int64 nie są eksportowane przez
  libtorch_cpu.so i odtworzono je według serialize.cpp 2.8.0. `Optim.deque_to_list`/`list_to_deque` używają
  `C10::List`. `LRScheduler` można dziedziczyć w Ruby: `get_lrs` wywołuje podklasa C++ (`get_current_lrs`,
  `step_count`). Dane: natywne `TensorDataset` i `Transforms::Stack`, `TensorExample`, `Samplers::BatchSize`
  (wynik `StreamSampler#next`) i `CustomBatchRequest`, `FullDataLoaderOptions` (wynik `DataLoaderBase#options`),
  `ChunkDatasetOptions` z kontrolą wartości C++, `WorkerException`, `Data.make_data_loader`,
  `Datasets.make_shared_dataset` i `Datasets.map`. ChunkDataset wymaga teraz `ChunkDatasetOptions` i działa jak C++:
  `preloader_count` wątków Ruby, bufor `cache_size`, łączenie `cross_chunk_shuffle_count` porcji, `get_batch()` bez
  argumentu, błąd wątku jako `WorkerException`. Jak w LibTorch 2.8.0 po `load` kolejne `reset` nie resetują czytnika
  ani samplera porcji.
- [x] Porównać kolejne kroki treningu, wznowienie z zapisu, kolejność próbek,
  ostatnią niepełną partię oraz zamykanie wątków po przerwaniu iteracji.
  [Program C++](tools/training_reference.cpp) daje 57 przypadków ([wyniki](audit/training-reference.tsv)): wartości
  domyślne i settery opcji, stany domyślne, 3 kroki treningu dla 8 konfiguracji (SGD z Nesterovem i tłumieniem,
  Adam i AdamW z amsgrad, Adagrad, RMSprop centered, LBFGS z i bez strong_wolfe) ze stanem po krokach, wznowienie
  z archiwum po 2 krokach, grupy parametrów, widok stanu, zero_grad, StepLR, ReduceLROnPlateau, harmonogram
  użytkownika, archiwa opcji, stanu i buforów, błędy konstruktorów, samplery (losowy z wznowieniem, sekwencyjny,
  rozproszone, strumieniowy), DataLoader z TensorDataset i Stack (drop_last, losowy, 2 wątki, dwie epoki),
  ChunkDataset z jednym wątkiem i błędy opcji. Zgadza się 57/57 wyników przy tych samych ziarnach i danych.
  Wznowienie LBFGS ze strong_wolfe kończy się w LibTorch 2.8.0 błędem „Cannot access storage of UndefinedTensorImpl”
  (zapis stanu z niezdefiniowanym tensorem); Ruby zgłasza ten sam błąd. Zatrzymanie wątków ChunkDataset po
  przerwaniu odczytu i `WorkerException` sprawdza test/training_api_test.rb.

**Warunek odbioru** — przebieg treningu po wznowieniu zgadza się z referencją C++.
Każdy wariant ładowania danych zwraca oczekiwane partie i zwalnia zasoby.

### 1.8 — TorchScript i serializacja

[Manifest 1.8](audit/jit-implemented.tsv) przypisuje ścieżkę Ruby każdemu z 1480 publicznych ID etapu
(1434 wiązania natywne i 46 adapterów), a [lista otwartych](audit/jit-open.tsv) jest pusta.
Adaptery to symbole bez eksportu w libtorch_cpu.so odtworzone w ext/rbtorch_ai/jit_extras.cpp według źródeł 2.8.0
oraz drobne odpowiedniki szablonów (SlotList, SlotIterator, TuplePacker, SourceRangeHasher, ErrorReport#<<).

- [x] Uzupełnić [częściowe powiązania](audit/inputs.tsv) dla Jit.load,
  Module.forward i save. Uwzględnić ExtraFilesMap, ReadAdapterInterface,
  argumenty nazwane, metody, parametry, bufory, grafy i typy wyników.
  `Jit.load(źródło, device:, extra_files:, load_debug_files:, unit:)` czyta ścieżkę, strumień albo obiekt Ruby
  z `size` i `read(pos, n, what)` (ReadAdapterInterface; wyjątek Ruby z `read` wraca jako ten sam wyjątek).
  `Module#forward(*args, **kwargs)` i `Method#call` konwertują argumenty według schematu i przekazują argumenty
  nazwane do LibTorch, które zgłasza błędy schematu. `Module#save(ścieżka_lub_io, extra_files:)`,
  `_save_for_mobile`, `to(device, dtype:)`, rejestracja parametrów, buforów, atrybutów i podmodułów, `named_*`,
  `clone`, `deepcopy`, `define`, właściwości i metody. Klasy IR (`Graph`, `Node`, `Value`, `Block`, `Use`, `Scope`,
  listy węzłów, atrybuty) trzymają `shared_ptr` grafu, a uchwyty usuniętych węzłów zgłaszają błąd zamiast odwołań
  do zwolnionej pamięci. `CompilationUnit`, `Function`, `GraphFunction`, `BuiltinOpFunction`, `Jit.compile`,
  `freeze`, `optimize_for_inference`, interpreter (`Stack`, `Code`, `InterpreterState`, `GraphExecutor`,
  `Operator`, `ArgumentSpec`), frontend (`SourceRange`, `Source`, `Lexer`, `Parser`, widoki drzewa, `SugaredValue`,
  `Resolver` z wywołaniami Ruby) i `Tracer.trace` z blokiem Ruby.
- [x] Rozliczyć osobno torch::save/load, archiwa wejściowe i wyjściowe,
  strumienie oraz publiczne narzędzia eksportu i importu obecne w wersji odniesienia.
  `RbTorchAI.save`/`load` i `Serialize::InputArchive`/`OutputArchive` mają osobne wiersze manifestu;
  `Jit.pickle`, `pickle_save`, `pickle_load`, `unpickle`, `Pickler`, `Unpickler`, `import_ir_module`,
  `load_jit_module_from_file`/`stream`, `parse_and_initialize_jit_module` i metadane tensorów są natywne.
  Graph#create_python_op i PythonOp#autograd_function wymagają CPythona i są dostępne w budowie --enable-python.
  [Program C++](tools/jit_reference.cpp) daje 28 przypadków ([wyniki](audit/jit-reference.tsv)), zgodnych 28/28:
  archiwum zapisane w C++ czyta Ruby, a archiwum zapisane w Ruby czyta C++ (wyniki forward, argumenty nazwane,
  metoda zwracająca krotkę, parametry, plik dodatkowy), a rekordy archiwum zapisanego przez Ruby i C++ są
  identyczne poza losowym serialization_id. Zgadzają się też grafy, schematy, pickle, kompilacja, śledzenie,
  freeze oraz komunikaty błędów wczytania i wywołania.

**Warunek odbioru** — zaufane modele i stany zapisane przez C++ można odczytać w Ruby
i odwrotnie. Zgadzają się wyniki, metadane, dodatkowe pliki i obsługa błędów.

### 1.9 — Rozszerzenia i konfiguracje sprzętowe

[Manifest 1.9](audit/ext-implemented.tsv) przypisuje ścieżkę Ruby 1254 z 1277 publicznych ID etapu
(1227 wiązań natywnych i 27 adapterów). [Lista otwartych](audit/ext-open.tsv) ma 23 ID z powodem: 14 funkcji
c10::xpu bez bibliotek XPU do linkowania i 9 funkcji, których libtorch_cpu/libtorch_python 2.8.0 nie eksportuje.
W 2.0.0 te 9 deklaracji ma status internal ([uzasadnienie](audit/non-public.tsv)), więc etap liczy 1268 ID,
a ext-open.tsv zawiera 14 ID XPU.
[Macierz wariantów](audit/hardware-1.9.tsv) zapisuje wynik budowy, instalacji, ładowania i testów.

- [x] Zamknąć wszystkie pozostałe publiczne pozycje, w tym rejestrację
  operatorów i klas, Stable ABI, integrację z CPythonem, API rozproszone,
  profilowanie i publiczne narzędzia kompilacji wskazane w 1.2.
  Rejestracja: `Library` z tagami, `RbTorchAI.dispatch`, jądra boxed i `CppFunction.make_from_boxed_kernel`,
  `Class_` (`def`, `def_static`, `def_property`, `_def_unboxed`, `Arg`, dokumentacja), `selective_class_`,
  `make_custom_class`, `register_custom_class(_method)`, `get_all_custom_classes_names` (rejestr Ruby, bo mapa
  LibTorch nie jest eksportowana), `Stable::Tensor`. Różne API C++: `Enumtype`, `ExpandingArray`,
  `count_tensors`, `Utils::SchemaInfo`, `IMethod`, strażniki `TorchDispatchMode`, `pickle_save`/`pickle_load`,
  `apply` i `unpack`. c10d (`C10d`): `HashStore`, `FileStore`, `PrefixStore`, `TCPStore`, `ReduceOp`, `Work`,
  `Backend` z podklasą Ruby, `ProcessGroup`, `GradBucket`, hooki komunikacji (kopie default_comm_hooks.cpp),
  narzędzia i `Tcputil`. AOTInductor: uchwyty tensorów, konwersje, `ProxyExecutor`,
  `Inductor::AOTIModelContainerRunnerCpu` uruchamia model .so z torch._inductor. Compiled autograd
  (`Dynamo::Autograd`): klucze pamięci podręcznej, `NodeCall(s)`, `TensorArg(s)`, `LiftedIValueArg(s)`,
  `TraceState`, `IValuePacker`, `PyCompilerInterface` z podklasą Ruby i `SwapSavedVariables`. Profilowanie
  stosów: `Unwind.unwind`, `symbolize`, `library_for`. CPython (`Python`, tylko --enable-python): THP* dla
  urządzeń, typów, układów, strumieni, generatorów i zmiennych, DynamicTypes, numpy, wyjątki, `PyWarningHandler`,
  `wrap_pybind_function`, `bind_module`. CUDA (tylko --enable-cuda): `C10::Cuda::CUDACachingAllocator`,
  `MemPool`, funkcje runtime i `CUDAKernelLaunchRegistry`. Funkcje bez eksportu, które nie zmieniają stanu
  LibTorch, są skopiowane z v2.8.0 (ext_c10d_hooks.cpp, ext_python_extras.cpp); pozostałe zgłaszają
  NotImplementedError. [Program C++](tools/ext_reference.cpp) daje 15 przypadków ([wyniki](audit/ext-reference.tsv)),
  zgodnych 15/15.
- [ ] Sprawdzić budowę i instalację dla macierzy z 1.2, w tym CUDA i XPU
  na Windows, jeśli LibTorch dostarcza dany wariant. Zweryfikować urządzenia,
  strumienie, synchronizację, transfery i obliczenia na właściwym sprzęcie.
  Linux CPU: `gem install --local rbtorch_ai-1.9.0.gem` i test/ext_api_test.rb bez błędów; c10d, runtime
  AOTInductor i --enable-python przechodzą testy na CPU. --enable-cuda buduje się i ładuje przeciw torch
  2.8.0+cu128, ale bez sterownika NVIDIA. XPU kompiluje się z nagłówkami SYCL, nie linkuje się bez
  libtorch_xpu (download.pytorch.org niedostępne). Windows x64 nie był dostępny. Otwarte: obliczenia CUDA i XPU
  na GPU oraz wszystkie warianty Windows.
- [x] Gdy backend zgłosi brak urządzenia, zakończyć jego testy i zapisać
  wynik „brak sprzętu”. Pozostawić otwarte tylko niewykonane przypadki
  do sprawdzenia na odpowiednim urządzeniu.
  CUDA: `device_count` 0 i „Found no NVIDIA driver” zapisane jako brak sprzętu; XPU: 14 ID w ext-open.tsv.

**Warunek odbioru** — każdy wymagany wariant ma wynik instalacji i dowód działania.
Brak sprzętu, sama rejestracja metody lub udane linkowanie nie potwierdzają obliczeń.

### Przykładowe mapowania do uzupełnienia lub sprawdzenia

Nazwy Ruby w tej tabeli są docelowe. Część istniejących metod wymaga
rozszerzenia o kolejne przeciążenia. Tabela nie deklaruje ich dostępności.

| Etap | PyTorch C++ API | Ruby | Co sprawdzić |
|---|---|---|---|
| 1.3 | `c10::IValue::toGenericDict` | `RbTorchAI::C10::IValue#to_generic_dict` | Typy kluczy i wartości |
| 1.4 | `at::Tensor::index` | `RbTorchAI::Tensor#index` | Lista TensorIndex i opcjonalne tensory |
| 1.5 | `at::TensorBase::remove_hook` | `RbTorchAI::Tensor#remove_hook` | Identyfikator z register_hook |
| 1.6 | `torch::nn::LinearOptions::bias` | `RbTorchAI::Nn::LinearOptions#bias` | Odczyt i oba warianty zapisu |
| 1.7 | `torch::optim::AdamOptions::lr` | `RbTorchAI::Optim::AdamOptions#lr` | Zmiana kroku uczenia |
| 1.8 | `torch::jit::Module::named_parameters` | `RbTorchAI::Jit::Module#named_parameters` | Rekurencja i nazwy |
| 1.9 | `torch::cuda::synchronize` | `RbTorchAI::Cuda.synchronize` | Bieżące i wskazane urządzenie |

### 2.0 — Warunki pełnego pokrycia

**Pokrycie = 100 × liczba zweryfikowanych publicznych sygnatur / liczba
wszystkich publicznych sygnatur LibTorch 2.8.0.** Sygnaturę zaliczamy raz,
po potwierdzeniu wszystkich konfiguracji, w których obowiązuje. Dla każdej
konfiguracji publikujemy również oddzielny wynik. Kilka przeciążeń może
korzystać z tej samej metody Ruby, ale każde wymaga osobnego dowodu.

- [ ] Porównać końcowy inwentarz z zakresem 1.2. Wyjaśnić wszystkie różnice,
  przypisać przeoczone deklaracje i zaktualizować liczbę wymaganych sygnatur.
- [ ] Opublikować pełną tabelę C++ → Ruby z wynikami, wersją kodu i konfiguracją.
  Oddzielić wiązania natywne od adapterów. Nie dodawać funkcji spoza PyTorch.
- [ ] Potwierdzić zgodność wszystkich argumentów, wyników, skutków ubocznych
  i błędów. Wykorzystać zapisane wyniki dla niezmienionego kodu. Każdy nowy
  przypadek wykonać raz zgodnie z [KNOWLEDGE.md](KNOWLEDGE.md).
- [ ] Sprawdzić kompletność RDoc, RuboCop, instrukcji budowania i instalacji
  z paczki na obsługiwanych platformach. Udokumentować zmiany względem 1.1.
- [ ] Wymagać równości licznika i mianownika bez zaokrąglania, globalnie
  i w każdej konfiguracji. Liczba braków, częściowych implementacji,
  nierozstrzygniętych deklaracji i niewykonanych wymaganych przypadków musi wynosić zero.

Jeżeli publicznej sygnatury nie da się jeszcze odwzorować w Ruby, pozostaje
ona w mianowniku i blokuje deklarację 100% oraz wydanie 2.0.

#### Stan wydania 2.0.0

Wersję 2.0.0 wydano na decyzję właściciela projektu, mimo że warunki pełnego pokrycia
powyżej nie są spełnione. Wydanie nie deklaruje 100%. Stan na kodzie 2.0.0:

- Zakres: 9 deklaracji bez `TORCH_API`/`TORCH_PYTHON_API`, nieobecnych w tablicy symboli
  dynamicznych libtorch_python.so i libtorch_cpu.so 2.8.0 (THP*_init, `registerDtypeObject`,
  `registerLayoutObject`, `initializeMemoryFormats`, `tensor_from_cuda_array_interface`, `unwind::stats`),
  ma status internal z podstawą `not-exported` (`python3 -B tools/api_scope.py --reclassify`,
  [uzasadnienie](audit/non-public.tsv)). Program C++ też nie może ich zlinkować. Mianownik: 18740 ID.
- [Tabela C++ → Ruby](audit/api-2.0.tsv) (`python3 -B tools/final_table.py`) ma wiersz dla każdego publicznego
  ID: etap, profile, ścieżkę Ruby, rodzaj wiązania i najsilniejszy zapisany dowód. [Podsumowanie](audit/api-2.0-summary.tsv):
  18726/18740 ID ma ścieżkę Ruby (9728 natywnych, 933 adaptery, 8065 z etapów 1.3–1.4 bez zapisanego rodzaju).
- Otwarte ID bez ścieżki: 14 funkcji `c10::xpu` (brak libtorch_xpu i GPU Intel).
- Dowody per ID: ATen 6043 values, 149 shape, 454 tylko błąd, 716 unavailable (jądro spoza CPU), 1 unsupported;
  c10 i pozostałe ATen 1444 + 726 untested; etapy 1.5–1.9 (6269 ID) mają tylko przypadki referencyjne etapu
  (54, 316, 57, 28, 15), bez tabeli dowodu per ID.
- Sprzęt: brak przebiegów CUDA i XPU na GPU oraz Windows x64 (CPU, CUDA, XPU) dla 2.0.0.
- Znane ograniczenie: hooki pack/unpack zapisanych tensorów nie są zakotwiczone dla GC.
- Poprawki 2.0.0: `C10::FunctionType.create` przyjmuje funkcję z `CompilationUnit#find_function`
  (regresja z 1.8), `Generator#set_pyobj` w wariancie --enable-python przyjmuje obiekt THPGenerator,
  test `Context.version_cudnn` zależy od `has_cudnn`, RuboCop bez uwag.

Punkty listy powyżej pozostają otwarte, dopóki nie zostaną zamknięte powyższe braki.

## Plan aktualizacji do LibTorch 2.15 (2.1–2.6)

**Cel serii 2.x: to samo pokrycie publicznego API co w 2.0.0, ale dla LibTorch 2.15.0.**
LibTorch 2.15.0 ukazał się 28.10.2026 (koła torch na PyPI, CUDA 13.2). Aktualizujemy bezpośrednio
z 2.8.0, bez wydań pośrednich: [narzędzia z 2.1](#21--narzędzia-aktualizacji-i-pomiar-różnic) porównują
dowolne dwie wersje, więc wersje 2.9–2.14 nie wnoszą osobnej wartości dla użytkowników gema.

Pomiar 2.8.0 → 2.15.0 ([katalog](audit/upgrade/2.8.0-2.15.0), [podsumowanie](audit/upgrade/2.8.0-2.15.0/summary.tsv)),
ten sam libclang (LLVM 19) dla obu wersji. Od 2.3 obejmuje wszystkie profile: cpu, runtime, distributed,
python, cuda, xpu i windows (w 2.1–2.2 tylko cztery pierwsze, stąd mniejsze liczby w opisie 2.2):

| Etap obszaru | Dodane | Zmienione | Usunięte | Przeniesione nagłówki | Tylko zapis typu |
|---|---:|---:|---:|---:|---:|
| 1.3 c10 | 224 | 30 | 225 | 451 | 32 |
| 1.4 ATen i Tensor | 307 | 56 | 419 | 0 | 20 |
| 1.5 Autograd | 41 | 24 | 5 | 53 | 0 |
| 1.6 torch::nn | 0 | 0 | 11 | 0 | 3 |
| 1.7 Trening i dane | 0 | 0 | 1 | 0 | 0 |
| 1.8 TorchScript | 13 | 1 | 1 | 11 | 2 |
| 1.9 Rozszerzenia | 313 | 34 | 42 | 14 | 1 |
| Razem | 898 | 145 | 704 | 529 | 58 |

Od 2.2 „zmienione” obejmuje też ID o tej samej tożsamości Clang z innym typem wyniku (USR go pomija),
a „tylko zapis typu” (`respelled`) to różnice zapisu bez zmiany typu (noexcept, aliasy `at::`/`c10::`).
„Usunięte” to deklaracje, których 2.15 nie ma albo których nie osiąga już z nagłówków zbiorczych
(np. c10/util/llvmMathExtras.h, `at::maybe_wrap_dim` z WrapDimUtils.h).

- Bez zmian zostaje 18097 identyfikatorów Clang (17857 w profilach cpu, runtime, distributed i python). Zachowują wpisy i dowody z 2.0.0, o ile nie zmienił się kod gema.
- Usunięte: 373 ID API nazwanych wymiarów (named tensors: `Dimname`, `NamedTensorMeta`, `namedinference`,
  `NamesMode`, przeciążenia `Dimname` operatorów, `UnflattenOptions::dimname/namedshape`), 66 `c10::llvm`,
  64 `c10::basic_string_view` (zastąpione przez `std::string_view`), `c10::utils::bitset` (`std::bitset`),
  uchwyty AOTInductor `MaybeOwningAtenTensorHandle`. Każde usunięte ID miało w 2.0.0 metodę Ruby.
- Przeniesione: 444 deklaracje c10/util do torch/headeronly/util (ten sam USR, nowa ścieżka nagłówka).
- Dyspozytor ATen: 3164 → 3110 schematów; 66 dodanych, 120 usuniętych (głównie przeciążenia Dimname),
  15 zmienionych ([operators.tsv](audit/upgrade/2.8.0-2.15.0/operators.tsv), np. `tril`/`triu` z `SymInt`,
  `_fused_rms_norm` zwraca parę).
- Kod skopiowany z LibTorch ([upstream_copies.tsv](tools/upstream_copies.tsv)): 27 z 31 plików źródłowych
  zmienionych, 2 usunięte (NamedTensor.cpp, NamedTensorUtils.cpp), 2 bez zmian.
- Kompilacja gema 2.0.0 z nagłówkami 2.15.0 (C++20, `make -k`): 69 błędów w 25 plikach, 29 z 49 jednostek
  bez pliku .o ([build.tsv](audit/upgrade/2.8.0-2.15.0/build.tsv)); pierwsze błędy zasłaniają kolejne.
- native.so 2.0.0 importuje 94 symbole LibTorch, których 2.15.0 nie eksportuje ([unresolved.tsv](audit/upgrade/2.8.0-2.15.0/unresolved.tsv)).

Każdy etap to wersja gema (2.2.0 … 2.6.0), jak w serii 1.x (decyzja właściciela projektu z 17.12.2026).
Usunięcie API z LibTorch usuwa odpowiadające metody Ruby. To zmiana niezgodna wstecz:
CHANGELOG wymienia je w wersji 2.2.0, która przełącza gem na LibTorch 2.15.

### 2.1 — Narzędzia aktualizacji i pomiar różnic

- [x] Jedno miejsce wersji: [LIBTORCH_VERSION](LIBTORCH_VERSION). Czytają je tools/libtorch.py
  (sprawdzenie nagłówków, nazwa inwentarza `audit/libtorch-<wersja>-cpu.tsv`, adres źródeł `v<wersja>`)
  i ext/rbtorch_ai/libtorch_version.rb (extconf.rb ostrzega przy innej wersji LibTorch).
- [x] Standard C++ wybierany według LibTorch: C++17 do 2.9, C++20 od 2.10 (TorchConfig.cmake `cxx_std_20`),
  także `/std:` dla MSVC. Skaner Clang używa tego samego standardu.
- [x] `tools/libtorch_fetch.py WERSJA KATALOG`: LibTorch CPU z koła torch na PyPI (gdy download.pytorch.org
  jest niedostępny), z bibliotekami CUDA runtime i CUPTI z ich kół oraz pustym libtorch.so.
- [x] `tools/libtorch_diff.py`: deklaracje (dopasowanie po USR, `changed` dla tej samej nazwy z innym typem),
  schematy dyspozytora, symbole native.so bez eksportu, zmiany skopiowanych plików źródłowych, błędy kompilacji, podsumowanie.
- [x] `tools/libtorch_upgrade.sh NOWA` łączy kroki i zapisuje wynik w audit/upgrade/STARA-NOWA. Dodatkowe nagłówki
  profili distributed i cuda są w tools/scan_profile.py, a nie w poleceniach.
- [x] Pomiar 2.8.0 → 2.15.0 powyżej. Gem pozostaje przy LibTorch 2.8.0.

### 2.2 — Kompilacja i ładowanie z LibTorch 2.15 CPU

Gem 2.2.0. Wyniki: `make` z LibTorch 2.15.0 bez błędów, `libtorch_diff.py symbols` bez nierozwiązanych
symboli, pełny zestaw testów CPU przechodzi raz (96 plików).

- [x] Usunąć 69 błędów kompilacji z [build.tsv](audit/upgrade/2.8.0-2.15.0/build.tsv). Kolejne warstwy błędów
  (simple.cpp, autograd, AOTI) poprawione do zera. Węzły autograd to `c10::intrusive_ptr<Node>`
  (`NodePtr` w autograd_api.hpp, `weak_intrusive_ptr` w rejestrze gvl.hpp); `requires` jest słowem kluczowym C++20.
- [x] Usunąć wiązania usuniętych ID, metody Ruby i testy. Lista ID: [removed-2.15.0.tsv](audit/removed-2.15.0.tsv)
  (679 `removed`, 129 `changed`). `ruby -I<build>/lib -Ilib tools/removed_methods.rb` zapisuje status metod
  Ruby ([methods.tsv](audit/upgrade/2.8.0-2.15.0/methods.tsv): 323 nadal związane, 7 dziedziczone, 133 bez wiązania),
  `libtorch_diff.py prune 2.15.0 methods.tsv` usuwa wiersze tabel audytu i bloki RDoc. CHANGELOG 2.2.0 wymienia
  152 usunięte metody (w tym adaptery Ruby i metody `close`).
- [x] Skopiowane pliki źródłowe: kopie potrzebne do budowy CPU przeniesione (nn_extras.cpp z data_parallel.h 2.15,
  `checkHasValidSetGetState` z pickler_helper.cpp, kod NamedTensor.cpp i NamedTensorUtils.cpp usunięty).
  Diffy MemoryOverlap.cpp, TensorIterator.cpp, Range.cpp i optim/serialize.cpp nie zmieniają skopiowanych ciał.
  Pozostałe diffy (engine.cpp, input_buffer.cpp, variable.cpp, kopie jit i CPython) przechodzą do 2.5 i 2.6.
- [x] `libtorch_diff.py symbols` dla nowego native.so i bibliotek 2.15.0: 0 nierozwiązanych symboli.
- [x] LIBTORCH_VERSION = 2.15.0. BUILDING_LINUX.md i BUILDING_WINDOWS.md opisują C++20 i tools/libtorch_fetch.py;
  tools/windows_dependencies.ps1 pobiera koło torch 2.15.0 z PyPI z SHA-256 z PyPI (`libtorch_fetch.py 2.15.0 --windows`),
  bo download.pytorch.org nie był osiągalny. Budowa Windows z 2.15.0 nie była uruchomiona.
- [x] Testy CPU raz. Referencje C++ nn, autograd, jit, liczb c10 i enumów c10 odtworzone na 2.15.0; różnice
  pochodzą z LibTorch (komunikaty błędów, `Float8_e4m3fn` nasyca do ±448, nowy dtype `bcomplex32`).

Do 2.3 i 2.4 zostają:
- 13 metod typowanych wiązań ID `changed` (np. `Context#allow_tf32_cudnn`, `Indexing.set_item`,
  `RecordFunction#before`) zniknęło z generatora aten_simple.py i wraca w 2.4 z nowymi typami;
  test/libtorch_changes.rb pomija je w testach widoczności.
- 131 metod Ruby, których wszystkie ID usunięto, nadal ma wiązanie (m.in. `C10::LLVM`, `C10::StringView`, składowe `ArrayRef`
  i `TensorAccessor` dziedziczone w 2.15 z nagłówków torch/headeronly). 2.3 przypisze je do nowych ID albo
  oznaczy jako spoza zakresu.

### 2.3 — Zakres publicznego API 2.15

Gem 2.3.0. Wynik: [scope.tsv](audit/scope.tsv) opisuje LibTorch 2.15.0; mianownik to **18 899 publicznych ID**
(było 18 740 dla 2.8.0). 17 886 ID ma wiązanie albo kandydata z 2.0.0; 999 ID dodanych lub zmienionych
w 2.15 i `THPStream_init` czeka w tabelach otwartych, obok 14 ID XPU bez sprzętu.

| Etap | Publiczne ID 2.15.0 | Z wiązaniem | Otwarte | Tabela otwarta |
|---|---:|---:|---:|---|
| 1.3 c10 | 3639 | 3385 | 254 | [c10-open.tsv](audit/c10-open.tsv) |
| 1.4 ATen i Tensor | 8668 | 8349 | 319 | [aten-open.tsv](audit/aten-open.tsv) |
| 1.5 Autograd | 467 | 402 | 65 | [autograd-open.tsv](audit/autograd-open.tsv) |
| 1.6 torch::nn | 2528 | 2528 | 0 | [nn-open.tsv](audit/nn-open.tsv) |
| 1.7 Trening i dane | 565 | 565 | 0 | [training-open.tsv](audit/training-open.tsv) |
| 1.8 TorchScript | 1492 | 1478 | 14 | [jit-open.tsv](audit/jit-open.tsv) |
| 1.9 Rozszerzenia | 1540 | 1179 | 361 (w tym 14 XPU bez sprzętu) | [ext-open.tsv](audit/ext-open.tsv) |
| Razem | 18899 | 17886 | 1013 | |

- [x] Inwentarz [libtorch-2.15.0-cpu.tsv](audit/libtorch-2.15.0-cpu.tsv) i skany LLVM 19 profili cpu, runtime,
  distributed, python, cuda (nagłówki CUDA 13 z kół nvidia-*) i xpu (SYCL z koła intel-sycl-rt). Profil windows
  wyprowadza `libtorch_diff.py windows` z profilu cpu i przynależności z 2.8.0 (10 deklaracji tylko dla MSVC
  przesuniętych jak sąsiednie); właściwy skan daje ręcznie uruchamiany workflow api-inventory.yml (2.6).
- [x] scope.tsv, scope-summary.tsv i sphinx-delta.tsv dla 2.15.0 (`api_scope.py --upgrade`). Indeks dokumentacji
  pozostaje z 2.0 (docs.pytorch.org niedostępny). NOT_EXPORTED sprawdzone przez nm na bibliotekach 2.15.0:
  `THPStream_init` jest teraz eksportowane i publiczne (otwarte w 1.9), 8 deklaracji zostaje w
  [non-public.tsv](audit/non-public.tsv). ID z kolizji USR nie zależą już od numeru linii.
- [x] ID bez zmian zachowują kandydata Ruby i dowód z 2.0.0. `libtorch_diff.py rescope` usuwa z tabel etapów
  wiersze ID usuniętych i zmienionych, przepisuje typ, nagłówek i profile ID bez zmian, a ID `added` i `changed`
  dopisuje do tabel otwartych z notą „added/changed in LibTorch 2.15.0”. Pomiar obejmuje teraz cuda, xpu i windows:
  [removed-2.15.0.tsv](audit/removed-2.15.0.tsv) ma 849 wierszy (w tym 35 ID tylko CUDA: 19 usuniętych i 16 zmienionych, oraz 6 z profilu windows, których nie ma w profilu CPU).
- [x] 103 metody Ruby, których ID zniknęły z zakresu, nadal mają wiązanie
  ([unscoped.tsv](audit/upgrade/2.8.0-2.15.0/unscoped.tsv)). 8 składowych `C10::ArrayRef` odpowiada nowym
  ID `c10::HeaderOnlyArrayRef` (przypisanie w 2.4), `C10d::NCCLPreMulSumSupplement.new` odpowiada
  `c10d::PreMulSumSupplement` (2.6). Pozostałe 94 (`C10::LLVM` 47, `C10::StringView` 31, `TensorAccessor` i
  `GenericPackedTensorAccessor` 13, `maybe_wrap_dims`, `maybe_wrap_dims_n`, `wrap_all_dims`) wiążą nagłówki
  nadal dostarczane z LibTorch 2.15, ale nieosiągalne z nagłówków zakresu albo z przestrzeni `detail`:
  zostają bez zmian jako metody spoza zakresu (bez zmiany niezgodnej wstecz), CHANGELOG 2.3.0 oznacza je jako
  przestarzałe.

### 2.4 — c10 i ATen (zrobione, wersja 2.4.0)

- [x] `libtorch_diff.py rebind` przypisał 100 ze 139 zmienionych ID (wszystkie etapy) do istniejących metod,
  które działają bez zmian w kodzie. Otwarte ID etapów 2.5 i 2.6 spadły przez to do 41, 13 i 341.
- [x] c10: 254 ID (224 dodane, 30 zmienionych). 229 z nich ma wpis w
  [c10-implemented-5.tsv](audit/c10-implemented-5.tsv) (tools/c10_additions.py; 191 natywnych, 38 adapterów):
  ext/rbtorch_ai/c10_additions.cpp, c10_devices.cpp i rozszerzenia registry, buffers, handles i conversions.
- [x] ATen: 319 ID (268 dodanych, 51 zmienionych), 66 nowych i 15 zmienionych schematów dyspozytora. 172 ID
  operatorów to partia 10 ([aten-implemented-10.tsv](audit/aten-implemented-10.tsv)), 147 weszło do partii 1–9 przez ich generatory.
  44 pozostałe deklaracje 1.4 z różnicy (39 dodanych, 5 zmienionych) mają status internal, m.in. interfejsy hooków
  CUDA, MTIA, XLA, XPU i MPS oraz `Tensor::__dispatch_*`.
- [x] Weryfikacja tylko nowych i zmienionych przeciążeń (`aten_verify.py --missing`): 191 ID porównanych z C++,
  144 zgodne w wartościach, 47 w komunikacie błędu (37 bez jądra CPU), 0 różnic. Dane nowych operatorów
  są napisane ręcznie (audit/aten-samples-added.json); tools/aten_samples.py nie uruchomiono z torch 2.15.0.
- [ ] Dowód zachowania pozostałych 382 nowych i zmienionych ID z tabel nazw: 257 ma test lub porównanie z C++
  (test/aten_additions_test.rb, test/c10_additions_test.rb), 125 ma status untested (63 ATen, 62 c10), głównie
  konstruktory klas błędów, alokatory i grafy wymagające akceleratora oraz pojedyncze gettery konfiguracji.
- Wariant --enable-cuda: accelerators.cpp się kompiluje, ext_cuda.cpp jeszcze nie (`MemPool`, `recordHistory`,
  `setUseOnOOM`, `createOrIncrefPool`): etap 2.6.

### 2.5 — Autograd, torch::nn, trening i TorchScript (zrobione, wersja 2.5.0)

- [x] Autograd: 467/467 ID (464 native, 3 adapter), 41 dodanych w 2.15; tabela autograd-open.tsv jest pusta.
  Kopie engine.cpp i input_buffer.cpp odpowiadają v2.15.0; cpp_hook.cpp, warnings.cpp i variable.cpp przejrzane,
  bez zmian zachowania. Usunięte ID i kotwiczenie Proców bez `Node::weak_from_this` załatwił etap 2.2.
- [x] torch::nn (2528 ID) i trening (565 ID): bez nowych deklaracji w 2.15, nn_options.py daje te same pliki.
- [x] TorchScript: 1492/1492 ID (1446 native, 46 adapter), 13 dodanych w 2.15; tabela jit-open.tsv jest pusta.
  Kopie w jit_extras.cpp porównane ze źródłami v2.15.0.
- [x] Referencje C++ etapów 1.5–1.8 na 2.15.0: 54, 316, 57 i 28 dawnych przypadków bez zmian, 15 nowych
  (9 autograd, 6 TorchScript); test/autograd_additions_test.rb sprawdza wyniki zależne od procesu i czasu.
- Liczniki `*_pyobject` węzła sprawdzono w 2.6 z interpreterem: bez obiektu Pythona `try_incref_pyobject` zwraca
  false, a pozostałe zgłaszają RuntimeError. Węzła utworzonego w Pythonie ani `retrieve_unpack_hook` z hookiem
  Pythona nie sprawdzono.

### 2.6 — Rozszerzenia, konfiguracje i wydanie (wersja 2.6.0)

- [x] 1.9: 1525 z 1540 ID ma ścieżkę Ruby (1499 natywnych, 26 adapterów;
  [manifest](audit/ext-implemented.tsv) z budów cpu, cuda i python). Doszły m.in. hooki i okna c10d, `Stable::Device`,
  `Stable::Accelerator`, obserwator AOTInductor, API alokatora CUDA i `thp_stream_init`.
  [ext-open.tsv](audit/ext-open.tsv) ma 15 ID XPU: 13 funkcji urządzenia i 2 konwersje na `sycl::queue`.
- [x] Referencja C++ rozszerzeń na 2.15.0: 15 dawnych przypadków bez zmian, 7 nowych
  ([ext-reference.tsv](audit/ext-reference.tsv)).
- [x] Kopie nieeksportowanego kodu w ext_c10d_hooks.cpp i ext_python_extras.cpp odpowiadają v2.15.0
  (tools/upstream_copies.tsv).
- [x] Warianty --enable-cuda (koło 2.15.0+cu132, CUDA 13.2) i --enable-python budują się i ładują, a testy rozszerzeń
  przechodzą bez GPU. XPU: tylko sprawdzenie składni źródeł z nagłówkami SYCL.
- [x] Model AOTInductor skompilowany przez torch 2.15.0 uruchomiony z Ruby (próba ręczna): wynik, obserwator, wymiana stałych.
- [x] Końcowa [tabela C++ → Ruby](audit/api-2.0.tsv): 18884 z 18899 publicznych ID.
- [ ] Obliczenia na GPU NVIDIA, linkowanie i uruchomienie XPU, budowa na Windows x64: brak sprzętu i bibliotek
  ([macierz wariantów](audit/hardware-1.9.tsv)).
- [ ] `at::cuda::MemPool` (ATen/cuda/MemPool.h) ma klasę Ruby `Cuda::MemPool`, ale jego nagłówek, tak jak
  `at::xpu::MemPool`, nie wchodzi do skanowanego zestawu, więc scope.tsv nie zawiera tych ID.
- [ ] Publikacja gema i tag: po decyzji właściciela.

### Procedura kolejnej aktualizacji LibTorch

1. `tools/libtorch_upgrade.sh NOWA` (Python z modułem clang, LIBCLANG, opcjonalnie NATIVE=native.so):
   pobiera obie wersje z PyPI, skanuje profile, zapisuje audit/upgrade/STARA-NOWA.
2. Kompilacja `make -k` z `LIBTORCH=<KATALOG>/libtorch-NOWA-cpu`, następnie `libtorch_diff.py build make.log audit/upgrade/STARA-NOWA`.
3. Poprawki według declarations.tsv (kolumny `change`, `stage`, `ruby`), operators.tsv i diffów skopiowanych źródeł.
4. `libtorch_diff.py symbols native.so <torch-NOWA>/torch` do zera, zmiana LIBTORCH_VERSION, generatory etapów.
5. `libtorch_diff.py removed audit/upgrade/STARA-NOWA NOWA`, `api_scope.py --reclassify` (status `removed`),
   generatory etapów (pomijają `libtorch.removed()`), budowa, `tools/removed_methods.rb` → methods.tsv,
   `libtorch_diff.py prune NOWA methods.tsv`; testy pomijają nazwy z methods.tsv przez test/libtorch_changes.rb.
6. Programy referencyjne C++ na NOWA: różnice to zachowanie LibTorch, zapisz nowe wyniki w audit/.
7. Zakres nowej wersji: skany wszystkich profili, `libtorch_diff.py windows` (bez maszyny Windows),
   `declarations` od nowa, `api_scope.py … --upgrade audit/upgrade/STARA-NOWA`, `libtorch_diff.py rescope`
   (tabele otwarte etapów, unscoped.tsv); szczegóły w audit/README.md.
8. `libtorch_diff.py rebind` dla zmienionych ID, których metody działają, potem generatory etapów i
   tools/c10_additions.py dla reszty.
9. Weryfikacja wyłącznie ID `added` i `changed` (`aten_verify.py --missing`); ID bez zmian zachowują dowody.

## Plan zgodności z Numo i Polars (2.7–2.10)

**Cel: przekazywanie danych między `RbTorchAI::Tensor`, `Numo::NArray` i Polars bez pośrednich tablic Ruby.**
Plan dotyczy gemów [numo-narray-alt](https://github.com/yoshoku/numo-narray-alt) 0.12.1
i [polars-df](https://github.com/ankane/ruby-polars) 0.27.1 (stan z 22.12.2026). Każdy etap to jedna wersja gema.

| Wersja | Zakres | Zależy od |
|---|---|---|
| 2.7 | Wspólna warstwa pamięci i konwersja z kopią: Tensor ↔ `Numo::NArray` | 2.6 |
| 2.8 | Współdzielenie pamięci z Numo i dane Numo w `RbTorchAI::Data` | 2.7 |
| 2.9 | Polars: `Series` i `DataFrame` ↔ Tensor przez Arrow C Data Interface | 2.7 |
| 2.10 | Dane treningowe z Polars: zbiory, partie z `LazyFrame`, przykłady | 2.8, 2.9 |

### Ustalenia wspólne

- **Zakres API.** Konwersje nie należą do PyTorch C++ API. Nie wchodzą do audit/scope.tsv ani do licznika
  18884/18899. Są wyjątkiem od zasady odwzorowywania wyłącznie PyTorch C++ API, zapisanym w KNOWLEDGE.md.
- **Zależności opcjonalne.** `require 'rbtorch_ai'` nie wczytuje Numo ani Polars, a gemspec ich nie wymaga.
  Obsługę włącza `require 'rbtorch_ai/numo'` lub `require 'rbtorch_ai/polars'`. Brak gema daje `LoadError`
  z nazwą pakietu do instalacji. numo-narray-alt wymaga Ruby >= 3.2, a polars-df >= 3.3; RbTorch_AI pozostaje przy >= 3.1.
- **Kopia jest domyślna.** Współdzielenie wymaga `share: true` i zgłasza `ArgumentError`, gdy jest niemożliwe.
  Nigdy nie przechodzi po cichu na kopię.
- **Typ nie zmienia się po cichu.** Typ bez odpowiednika zgłasza `TypeError` z podpowiedzią, jak go przekonwertować.
  Zmianę typu włącza `dtype:`.
- **Urządzenia i autograd.** Eksport przyjmuje gęsty tensor CPU. Dla tensora z GPU błąd wskazuje `cpu`,
  a dla tensora z `requires_grad` wskazuje `detach`. Widoki sprzężone i zanegowane są rozwijane przed eksportem.
- **Bez zmian w obcych klasach.** Gem nie dopisuje metod do `Numo::NArray` ani klas `Polars`.

### Typy danych

| Typ Tensor | Numo | Polars | Uwagi |
|---|---|---|---|
| float32, float64 | SFloat, DFloat | Float32, Float64 | |
| int8, int16, int32, int64 | Int8, Int16, Int32, Int64 | te same nazwy | |
| uint8, uint16, uint32, uint64 | UInt8, UInt16, UInt32, UInt64 | te same nazwy | LibTorch ma mniej operacji dla uint16–uint64 |
| bool | Bit | Boolean | Numo i Arrow pakują bity, więc zawsze kopia |
| complex64, complex128 | SComplex, DComplex | brak | Polars: `TypeError` |
| float16 | brak | Float16 | Numo: wymaga `dtype: :float32` |
| bfloat16 i typy kwantyzowane | brak | brak | wymagają jawnej konwersji |
| brak | RObject | String, List, Struct, Decimal, Object | `TypeError` |
| int64 lub int32 po jawnej zgodzie | brak | Date, Datetime, Duration, Time, Categorical, Enum | etap 2.10 |

### 2.7 — Numo::NArray: konwersja z kopią (zrobione, wersja 2.7.0)

| Metoda Ruby | Działanie |
|---|---|
| `RbTorchAI.from_numo(narray, dtype: nil, device: nil)` | Tensor o kształcie i typie tablicy Numo |
| `RbTorchAI::Tensor#to_numo(dtype: nil)` | `Numo::NArray` o kształcie i typie tensora |

- [x] Natywna warstwa ext/rbtorch_ai/interop.cpp: tensor z bajtów lub spakowanych bitów i odwrotnie. Rozmiar danych
  i przepełnienie są sprawdzane przed kopiowaniem. Korzysta z niej także 2.9.
- [x] `from_numo` i `to_numo` przez publiczne `to_binary` i `from_binary` Numo, bez kompilowania z nagłówkami Numo.
  Te same testy przechodzą z pierwotnym numo-narray 0.9.2.1.
- [x] `Numo::Bit` ↔ bool: rozpakowanie i spakowanie bitów, także gdy liczba elementów nie dzieli się przez 8.
- [x] Widoki Numo (transpozycja, krok, lista indeksów) i nieciągłe tensory. Tablice puste i zerowymiarowe.
  Tablice o odwróconej kolejności bajtów są zamieniane przed kopią.
- [x] `RbTorchAI.tensor(narray)` jako skrót do `from_numo`, gdy obsługa Numo jest wczytana.
- [x] Testy: test/numo_test.rb; bez gema wykonują się tylko testy ładowania. Każdy typ z tabeli, wartości graniczne, NaN,
  nieskończoności, błędy.
- [x] Gemfile: opcjonalna grupa `interop` z numo-narray-alt (od 2.9 także polars-df). KNOWLEDGE.md, README, RDoc i CHANGELOG.

Pomiar dla 10 mln wartości float32 (Linux x86_64, 4 rdzenie, najlepszy z 5 przebiegów): `from_numo` 41 ms, `to_numo` 39 ms,
droga przez tablicę Ruby (`to_a` i `RbTorchAI.tensor`, jeden przebieg) 5,5 s. Każda konwersja kopiuje dane dwa razy:
przez napis binarny Ruby. Wspólna pamięć z 2.8 usuwa obie kopie.

**Warunek odbioru** — spełniony na Linuksie CPU: dla każdego wspólnego typu konwersja w obie strony zachowuje kształt,
typ i bajty (dla `Numo::Bit` wartości), a gem zainstalowany z paczki ładuje się bez Numo. Windows i GPU: niesprawdzone.

### 2.8 — Numo::NArray: wspólna pamięć i dane treningowe (zrobione, wersja 2.8.0)

| Metoda Ruby | Działanie |
|---|---|
| `RbTorchAI.from_numo(narray, share: true)` | Tensor na pamięci Numo; zapis widać po obu stronach |
| `RbTorchAI::Tensor#to_numo(share: true)` | Numo czyta pamięć tensora; pierwszy zapis w Numo tworzy kopię |
| `RbTorchAI::Data::Datasets::NumoDataset.new(features, target = nil, share: false)` | Zbiór przykładów z tablic Numo |

- [x] Numo → Tensor: `at::from_blob` na wskaźniku z `nary_get_pointer_for_read_write` i `nary_get_offset`.
  Funkcje są wyszukiwane w czasie działania w załadowanej bibliotece narray, bo gem nie linkuje się z Numo.
  Nieciągłe widoki, `Bit`, tablice zamrożone i o odwróconych bajtach zgłaszają `ArgumentError`.
- [x] Tensor trzyma `Numo::NArray` przez `gvl::Held`. Deleter LibTorch może działać w dowolnym wątku,
  więc tylko kolejkuje zwolnienie.
- [x] Tensor → Numo: `from_binary` na zamrożonym napisie wskazującym pamięć tensora. Numo nie jest właścicielem
  tej pamięci i kopiuje ją przed zapisem. Napis jest zamrażany przez `rb_obj_freeze`, bo `String#freeze` kopiuje
  krótkie napisy, i trzyma pamięć tensora. Adres wyniku jest porównywany z adresem tensora.
- [x] Pamięci współdzielonego tensora nie można powiększyć (`set_resizable(false)`), jak po `Tensor.numpy()` w PyTorch.
- [x] Ograniczenie opisane w RDoc i README: `NArray#free` i `store_binary` zwalniają lub podmieniają bufor mimo
  istniejącego tensora. Gem nie może tego wykryć.
- [x] `NumoDataset` dla istniejących samplerów i DataLoader (także z wątkami), bez tworzenia tablic Ruby. Domyślnie kopiuje
  dane raz, `share: true` korzysta z pamięci tablic.
- [x] Testy czasu życia: GC i `GC.compact` po usunięciu każdej ze stron, widoki, zwolnienie przez autograd i w wątkach Ruby.

Utworzenie wspólnego tensora lub tablicy dla 10 mln wartości float32 trwa kilka mikrosekund (kopia z 2.7: około 40 ms).

**Warunek odbioru** — spełniony na Linuksie CPU: testy przechodzą z numo-narray-alt 0.12.1 i numo-narray 0.9.2.1,
Valgrind nie zgłasza odczytów zwolnionej pamięci w testach czasu życia, a regresja liniowa na `NumoDataset` daje te same
wagi co na `TensorDataset` przy tym samym ziarnie. Windows: niesprawdzone.

### 2.9 — Polars: Series i DataFrame (zrobione, wersja 2.9.0)

| Metoda Ruby | Działanie |
|---|---|
| `RbTorchAI.from_polars(series, dtype: nil, device: nil, null: :raise, share: false)` | Tensor 1D, a z typu `Array` tensor wielowymiarowy |
| `RbTorchAI.from_polars(frame, dtype: nil, device: nil, null: :raise)` | Tensor 2D: wiersze × kolumny |
| `RbTorchAI::Tensor#to_polars(name: nil, schema: nil)` | `Series` dla 1D, `DataFrame` dla 2D, `Series` typu `Array` dla 3D i więcej |

- [x] Wymiana przez [Arrow C Stream](https://arrow.apache.org/docs/format/CStreamInterface.html): `arrow_c_stream`
  w polars-df zwraca obiekt, którego `to_i` jest adresem `ArrowArrayStream`. Struktury ABI są zdefiniowane w
  ext/rbtorch_ai/arrow.cpp, bez zależności od Arrow, Rust i Numo. `Series#to_numo` nie nadaje się na drogę pośrednią,
  bo przechodzi przez tablicę Ruby i zamienia liczby całkowite z brakami na DFloat.
- [x] Import `Series`: wiele fragmentów, niezerowe `offset` po `slice`, pusta seria, mapa bitowa braków,
  Boolean spakowany w bitach, `Array` o stałej szerokości, także zagnieżdżony.
- [x] Braki danych: `null: :raise` (domyślnie, błąd podaje nazwę kolumny i liczbę braków), `null: :nan`
  (tylko typy zmiennoprzecinkowe lub z `dtype:`), `null: wartość` (wypełnienie, bez cichej zmiany typu),
  `null: :mask` (para: wartości i maska bool, true oznacza obecną wartość).
- [x] Import `DataFrame`: kolumny leżą w osobnych buforach, więc macierz powstaje przez jedną kopię
  (przy zmianie typu, brakach lub wielu fragmentach dochodzą kopie pośrednie).
  Różne typy kolumn wymagają `dtype:`; błąd wymienia kolumny i ich typy.
- [x] `share: true` tylko dla liczbowej `Series` z jednym fragmentem i bez braków. Dane Polars są niezmienne, a tensor
  nie ma trybu tylko do odczytu, więc RDoc ostrzega przed operacjami w miejscu. Bufor zwalnia `release` z Arrow.
- [x] Eksport: obiekt z `arrow_c_stream`, który przyjmują `Polars::Series.new` i `Polars::DataFrame.new`.
  Bufor trzyma `at::Tensor` do wywołania `release`, bez API Ruby. Strumień nieodebrany przez Polars zwalnia GC.
  Dane, na których Polars kończy się wyjątkiem `fatal` (np. zerowy wymiar wewnętrzny), są odrzucane wcześniej.
- [x] Błąd w połowie strumienia zwalnia pobrane tablice i schemat. Strumień jest odczytywany raz.
- [x] Testy: test/polars_test.rb; bez gema wykonuje się tylko test ładowania. Każdy typ z tabeli, wszystkie tryby
  `null:`, fragmenty, `slice`, wątki, wycieki po wielu konwersjach.

Pomiar dla 10 mln wartości float32 (Linux x86_64, 4 rdzenie, najlepszy z 5 przebiegów): `Series` → Tensor 5,4 ms, Tensor →
`Series` 4,2 ms, `DataFrame` 1 mln × 10 → Tensor 8,5 ms, Tensor → `DataFrame` 22,4 ms. Droga przez `to_a` i
`RbTorchAI.tensor` trwa 5,0 s.

**Warunek odbioru** — spełniony na Linuksie CPU z polars-df 0.27.1: `Series` i `DataFrame` bez braków wracają z tensora
z tymi samymi wartościami, typami i nazwami podanymi w `name:` lub `schema:`. Valgrind nie zgłasza błędów pamięci w testach
czasu życia. Windows i GPU: niesprawdzone.

### 2.10 — Polars w treningu (zrobione, wersja 2.10.0)

| Metoda Ruby | Działanie |
|---|---|
| `RbTorchAI::Data::Datasets::PolarsDataset.new(frame, features:, label: nil, **opcje)` | Zbiór z `DataFrame`: cechy i etykiety z kolumn |
| `RbTorchAI::Data::Datasets::PolarsBatches.new(lazy_frame, features:, batch_size:, label: nil, **opcje)` | Kolejne partie z `LazyFrame` bez wczytania całości |
| `RbTorchAI.from_polars(frame, as: :hash)` | Hash: nazwa kolumny → osobny tensor; kolumny mogą mieć różne typy |
| `RbTorchAI.from_polars(data, temporal: :integer, categorical: :codes)` | Daty, czas i kategorie jako int64 |
| `RbTorchAI.polars_categories(data)` | Lista kategorii, na którą wskazują kody |

Opcje zbiorów to `dtype:`, `null:`, `temporal:` i `categorical:`.

- [x] `PolarsDataset`: konwersja raz przy tworzeniu, potem wybór wierszy przez `index_select`. Działa z istniejącymi
  samplerami i DataLoader. Partia jest gotowym `Example` z tensorami, więc nie potrzebuje `Transforms::Stack`.
- [x] `PolarsBatches` na `LazyFrame#collect_batches` i interfejsie zbiorów stanowych, z `each`, `save` i `load` pozycji.
  Porcje Polars są łączone i dzielone na partie. Zależność od niestabilnej metody jest w jednej klasie.
  Silnik jest ustawiony na `streaming`, bo domyślny w polars-df 0.27.1 zbiera najpierw cały wynik.
- [x] Kolumny czasu jako int64 po `temporal: :integer`, z jednostką w RDoc. `Categorical` i `Enum` jako kody
  po `categorical: :codes`; słownik zwraca osobna metoda. Bez tych opcji: `TypeError` z podpowiedzią.
  Kody `Categorical` zależą od historii procesu, więc RDoc i README zalecają `Enum` dla zapisywanych modeli.
- [x] Przykłady: examples/polars_training.rb (Parquet → model → predykcje jako kolumna) i examples/numo_training.rb.
- [x] Tabela sprawdzonych wersji i procedura sprawdzania nowych wydań w README.
- [x] Windows: brak obsługi zapisany w README. Gotowy pakiet polars-df jest dla `x64-mingw-ucrt`, a RbTorch_AI używa
  Ruby MSVC (`x64-mswin64`). Kompilacji obu gemów na MSVC nie sprawdzono. Zalecane jest WSL 2.

**Warunek odbioru** — spełniony na Linuksie CPU: oba przykłady działają z zainstalowanego gema, a `PolarsBatches` podaje
każdy wiersz dokładnie raz. Zużycie pamięci nie rośnie z liczbą partii: przy 80 mln wierszy (3,2 GB danych, 9 kolumn, partie
po 1024) maksimum w każdych kolejnych 10 mln wierszy pozostaje poniżej 1 GB i nie rośnie. GPU: niesprawdzone.

### Poza planem

- Bezpośrednia wymiana danych na GPU: Numo i polars-df trzymają dane w pamięci CPU. Tensor trafia na GPU przez `device:` lub `to`.
- Funkcje Numo i Polars wykonywane przez LibTorch oraz tensory jako wyrażenia Polars.
- red-arrow i inne gemy z Arrow. Warstwa z 2.9 może je obsłużyć później, jeśli udostępnią ten sam strumień.

## Poprawka 2.10.1 — podklasy Ruby modułów

- [x] `Nn::Module` i gotowe warstwy mają `initialize`, więc klasa Ruby może po nich dziedziczyć i wywołać `super`.
- [x] `Sequential` i `AnyModule` wywołują metodę Ruby `forward` podklasy `Nn::Module` z jednym tensorem.
- [x] Moduły nadrzędne zwracają ten sam obiekt Ruby. Obiekt żyje, dopóki osiągalny jest uchwyt modułu nadrzędnego,
  a nieużywane modele GC usuwa.
- [ ] `clone` i `Parallel.replicate` podklas Ruby: na razie RuntimeError ze wskazówką, by przenieść stan przez `save` i `load`.
- [ ] Nadpisane w Ruby `forward` gotowej warstwy wewnątrz `Sequential`: na razie RuntimeError.
- [ ] Nadpisane w Ruby `train` i `eval`: moduł nadrzędny ich nie wywołuje.

## Poprawka 2.10.2 — Windows, Ruby 3.1–4.0 i CI

- [x] Budowa z LibTorch 2.15.0 i C++20 w MSVC, także równoległa z jom.
- [x] Budowa z Ruby 3.1.
- [x] CI: Minitest i Cucumber na pięciu wersjach Ruby, na Ubuntu 24.04, Windows i Linuksie z MSVC w Wine.
- [ ] Numo i Polars na Windows: gotowe pakiety polars-df są tylko dla Ruby z MinGW.
- [ ] CUDA na Windows oraz obliczenia na GPU: brak sprzętu.

## 2.11 — wymiana bajtów

- [x] `RbTorchAI.from_bytes` i `Tensor#to_bytes` w pliku wczytywanym jawnie, bez zmian w rozszerzeniu natywnym.
- [ ] Wariant bez kopiowania.

## Linux ARM64

- [x] CI: budowa, Minitest i Cucumber na Ubuntu 24.04 ARM64.
- [x] Referencja torch::nn niezależna od kolejności losowania wag w konstruktorze LibTorch.
- [ ] macOS na Apple Silicon: niesprawdzone.
- [ ] Windows ARM64: PyPI nie ma dla niego pakietu torch 2.15.0.

## Plan wydajności (2.12–2.15)

Cel: czas operacji z Ruby bliski C++ bez zmiany wyników i API. Każdy etap zaczyna się i kończy pomiarem
z [benchmarks](benchmarks/README.md), a zmiana bez mierzalnego zysku nie trafia do wydania.

### Pomiary wyjściowe (2.11.0)

Dodanie dwóch małych tensorów trwało 14,5 µs, a w C++ 0,52 µs. Przyczyny:

| Przyczyna | Skutek |
|---|---|
| `extconf.rb` nie ustawiał poziomu optymalizacji, a dla 49 z 58 plików wymuszał `-O0` | Z Ruby z rbenv i ruby-build cały kod wiązań działał bez optymalizacji |
| Odrzucenie przeciążenia przez wyjątek C++ | Kilka µs dla metod z wieloma przeciążeniami, np. `to` i `+` ze skalarem |
| GC nie znał rozmiaru tensorów | Pętla 1000 × 4 MB trzymała 4,3 GB, a każda operacja dostawała nową pamięć od systemu |
| Ogólna konwersja każdej liczby w `tensor` | 47 ms dla 100 tys. liczb |

### 2.12 — Kompilacja, dyspozytor i pamięć (zrobione, wersja 2.12.0)

- [x] `-O2` dla całego rozszerzenia na Linuksie. Czas budowy na 4 rdzeniach: 4:00 → 4:52 min, biblioteka: 80 → 21 MB.
- [x] Dyspozytor odrzuca typy bez wyjątków, a opis argumentów schematu powstaje raz, przy rejestracji.
- [x] Uchwyty tensorów na liście zamiast w tablicy mieszającej.
- [x] GC zna rozmiar pamięci CPU: pętla 1000 × 4 MB zajmuje 0,2 GB. Widoki i pamięć współdzielona nie są liczone.
- [x] Szybkie wczytywanie liczb w `RbTorchAI.tensor`.
- [x] Benchmarki Ruby i C++.

Najkrótszy czas z trzech rund wykonanych na przemian, Ruby 3.3.6, LibTorch 2.15.0 CPU, jeden wątek, współdzielona maszyna x86_64:

| Operacja | 2.11.0 [µs] | 2.12.0 [µs] | Przyspieszenie | C++ [µs] |
|---|---:|---:|---:|---:|
| `x.add(x)`, 2×3 | 14,5 | 1,82 | 7,98× | 0,52 |
| `x + 1.5`, 2×3 | 15,4 | 3,70 | 4,17× | 1,82 |
| `x.add_(x, alpha: 0)`, 2×3 | 12,6 | 1,21 | 10,4× | 0,34 |
| `x.relu`, 2×3 | 6,18 | 1,86 | 3,32× | 0,53 |
| `x.reshape([3, 2])` | 11,7 | 1,49 | 7,83× | 0,33 |
| `x.to(:float64)` | 26,9 | 3,00 | 8,95× | 0,68 |
| `zeros([2, 3], dtype: :float64)` | 11,0 | 1,89 | 5,84× | 0,33 |
| `cat` ośmiu tensorów | 13,1 | 2,58 | 5,09× | 0,92 |
| Warstwa `Linear` 4→4 | 12,0 | 8,32 | 1,45× | 3,36 |
| Sieć z dwiema warstwami, 32 wiersze | 38,9 | 17,4 | 2,24× | 12,1 |
| `SGD#step` | 4,66 | 3,23 | 1,44× | 2,58 |
| `Adam#step` | 48,5 | 41,0 | 1,18× | 35,5 |
| Krok treningu, 32×16 | 181 | 98,6 | 1,84× | 76,0 |
| Krok treningu, 4096×1024 | 7135 | 5867 | 1,22× | 6565 |
| `from_blob`, 100 tys. liczb | 4305 | 438 | 9,83× | – |
| `tensor`, 100 tys. liczb | 46524 | 1739 | 26,8× | – |
| `x + 1.0`, 4 MB | 2054 | 792 | 2,59× | 370 |
| Epoka DataLoader, 1024 przykłady | 18674 | 3461 | 5,40× | – |

W warstwie `Linear` kod wiązań zajmuje 4% czasu. Reszta różnicy względem C++ to głównie malloc: GC zwalnia tensory
później i partiami, więc kolejna operacja rzadziej dostaje pamięć z cache procesora.

**Warunek odbioru** — spełniony na Linuksie x86_64 CPU: wszystkie pliki testów przechodzą, a 63 785 wywołań z tools/aten_verify.py
daje 0 rozbieżności z C++ i 6840 z 6840 zgodnych schematów. Windows (flagi bez zmian), ARM64 i GPU: niesprawdzone.

### 2.13 — Obliczenia bez GVL (zrobione, wersja 2.13.0)

- [x] Dyspozytor, warstwy i funkcje `nn` oraz krok optymalizatora zwalniają GVL od 262 144 elementów wejścia (w warstwach także
  parametrów). Widoki, metadane i mniejsze operacje go trzymają. Próg zmienia `RbTorchAI.gvl_threshold=`.
- [x] Po długim czekaniu na GVL wątek zatrzymuje go w kolejnych operacjach, aż odpracuje ten czas.
- [x] Operatory, moduły, hooki i domknięcia zdefiniowane w Ruby przejmują GVL przez `gvl::ruby`.
- [x] Kopie argumentów żyją do końca operacji, a GC nie przechodzi po grafie gradientów, gdy operacja może go zmieniać.
- [x] `Timeout`, `Thread#raise` i `Thread#kill` w trakcie operacji i `backward` nie omijają już destruktorów C++.
- [x] Zasady pracy z wątkami w [README](README.md#wątki).

Najkrótszy czas z kilku rund, 4 rdzenie współdzielonej maszyny, `OMP_NUM_THREADS=1`:

| Pomiar | 2.12.0 | 2.13.0 |
|---|---:|---:|
| 40 × `matmul` 600×600 w jednym wątku | 186 ms | 170 ms |
| Ta sama praca w każdym z czterech wątków | 770 ms | 261 ms |
| Najdłuższa przerwa innego wątku przy `matmul` 3000×3000 | 536 ms | 9 ms |

Mała operacja wykonuje do 2% więcej instrukcji (Valgrind: `add` 12 029 → 12 214, `zeros` 12 037 → 12 267, `SGD#step` 29 881 → 30 117,
sieć dwuwarstwowa 91 176 → 91 373, warstwa `Linear` 30 045 → 28 948). Czasu nie podajemy, bo szum maszyny (kilkanaście procent) był większy.

Ograniczenie: gdy inny wątek liczy bez przerwy w samym Ruby, duża operacja może czekać na GVL do 100 ms. Pierwsza wersja kodu
wydłużała wtedy 20 mnożeń 600×600 ze 115 do 2107 ms. Po dodaniu odpracowania trwają 194–365 ms,
a z `gvl_threshold = nil` 82–198 ms, kosztem drugiego wątku.

**Warunek odbioru** — spełniony na Linuksie x86_64 CPU: 261 ms (< 300), 9 ms (< 20) i do 2% kosztu (< 5%). Wszystkie pliki testów przechodzą
z progiem domyślnym, a z progiem 0 jedyny błąd to sprawdzenie wartości domyślnej.
63 785 wywołań z tools/aten_verify.py z progiem 0 daje 0 rozbieżności z C++ i 6840 z 6840 zgodnych schematów. Windows, ARM64 i GPU: niesprawdzone.

### 2.14 — Szybsze partie danych (zrobione, wersja 2.14.0)

- [x] `TensorDataset`, `MNIST` i `NumoDataset` z `Transforms::Stack` wybierają całą partię jednym wywołaniem LibTorch, także po
  `Transforms::Normalize`. Własny zbiór w pamięci robi to samo po zdefiniowaniu `stacked_batch`.
- [x] Podklasy ze zmienionym `get`, gradienty, inne układy pamięci i błędne indeksy idą dotychczasową drogą z tymi samymi błędami.
- [x] `from_bytes(..., share: true)` korzysta z pamięci napisu bez kopiowania.
- [x] GC nie liczy już pamięci tensorów, które ma też LibTorch lub inny obiekt (parametry, gradienty, dane zbioru). W 2.12 każde ich pobranie
  dodawało pełny rozmiar: w próbie pięć epok MNIST uruchomiło GC 781 razy, a po poprawce 4 razy.

Epoka z partiami po 32, w jednym wątku LibTorch, trzy rundy na przemian, najkrótszy czas:

| Zbiór | 2.12.0 [ms] | 2.14.0 [ms] | Przyspieszenie |
|---|---:|---:|---:|
| Własny zbiór z danymi w tensorach i `stacked_batch`, 1024 × 16 | 2,66 | 0,24 | 11× |
| Ten sam zbiór bez `stacked_batch` | 2,70 | 2,99 | bez zmian |
| `TensorDataset`, 1024 × 16 | 1,36 | 0,19 | 7,2× |
| `MNIST`, 10 000 obrazów | 63,2 | 19,7 | 3,2× |
| `MNIST` z `Normalize` | 112 | 28,5 | 3,9× |
| `MNIST` z `Normalize` i 4 wątkami | 152 | 63,3 | 2,4× |

Dla danych w pamięci wątki DataLoader spowalniają odczyt, bo partia powstaje szybciej niż przekazanie jej między wątkami.
Mają sens, gdy `get` czyta pliki albo liczy w LibTorch na dużych tensorach.

**Warunek odbioru** — spełniony na Linuksie x86_64 CPU dla zbiorów z gotową partią: epoka z tabeli wyjściowej po dodaniu `stacked_batch` jest 11 razy
szybsza, a partie przy tym samym ziarnie są identyczne (test/batch_test.rb). Zbiór pobierany po jednym przykładzie nie przyspieszył.
Windows, ARM64 i GPU: niesprawdzone.

### 2.15 — Wcześniejsze zwalnianie pamięci i krótsza budowa (zrobione poza GPU, wersja 2.15.0)

- [x] `RbTorchAI.tidy` zwalnia tensory utworzone w bloku na jego końcu, a `RbTorchAI.keep` zachowuje wskazane. To rozszerzenie gema,
  bo PyTorch C++ nie ma takiego API ([zasady](README.md#zwalnianie-pamięci)).
- [ ] Rozmiar pamięci GPU zgłaszany GC. Wymaga testu na sprzęcie.
- [x] Krótsza budowa: simple.cpp podzielony na trzy pliki, lżejsze nagłówki w api.hpp i gvl.hpp oraz -O1 dla plików, przez które
  nie przechodzą wywołania operatorów, warstw i optymalizatorów.

Jeden wątek LibTorch, zakres z trzech lub czterech rund:

| Pomiar | Bez `tidy` | W bloku `tidy` |
|---|---:|---:|
| `x + 1.0` na 4 MB, blok na jedną operację (C++: 334–418 µs) | 904–1004 µs | 358–433 µs |
| 20 operacji po 4 MB w jednym bloku, średnia | 22–24 ms | 33–37 ms |
| To samo, gdy glibc nie oddaje pamięci (`MALLOC_TRIM_THRESHOLD_`, `MALLOC_MMAP_THRESHOLD_`) | 15–17 ms | 16–17 ms |
| Krok treningu, partia 1024, warstwy 512, najkrótszy | 20–23 ms | 20–22 ms |

Wniosek: `tidy` daje przewidywalne zwalnianie pamięci, ale na CPU zwykle nie przyspiesza treningu, a szczyt pamięci zmienia się o kilka procent,
bo od 2.12 GC zna rozmiar tensorów. Blok z wieloma dużymi tensorami jest wolniejszy, bo glibc oddaje i pobiera pamięć za każdym razem.

Budowa od zera, `make -j4`, jedna po drugiej: 2.14.0 381 s, 2.15.0 249 s (−35%). Na tej samej maszynie przed jej restartem 2.14.0 trwała 324 s.
Wywołanie małej operacji wykonuje od 0 do 3% więcej instrukcji (`add_tensor` 12 264 → 12 408, `linear_forward` 29 421 → 30 326,
mały krok treningu 468 359 → 477 123).

**Warunek odbioru** — częściowo spełniony na Linuksie x86_64 CPU. `x + 1.0` w bloku jest poniżej 1,5 czasu C++. Budowa trwa 249 s zamiast
zakładanych 240 s. Wszystkie pliki testów przechodzą, z progiem GVL 0 jedyny błąd to sprawdzenie wartości domyślnej, a Valgrind nie zgłasza błędów
w test/tidy_test.rb. Windows, ARM64 i GPU: niesprawdzone.
