// Part of PQL; include "pql/pql.hpp", which brings in every part in order.
#pragma once

#include "pql/learner.hpp"

#include <random>

namespace pql {

struct GbdtLearner : Learner {
	struct Node {
		int32_t feature = -1;
		float threshold = 0.0f;
		int32_t left = -1, right = -1;
		float value = 0.0f;
	};
	std::vector<Node> nodes;
	std::vector<int32_t> roots;
	double base_score = 0.0;

	const char *Arch() const override {
		return "gbdt";
	}
	bool Explainable() const override {
		return true;
	}
	size_t ParamBytes() const override {
		return nodes.size() * sizeof(Node) + roots.size() * sizeof(int32_t);
	}
	void EntityInputs(const FeatureSpec &features, std::vector<std::string> &numeric,
	                  const std::vector<FeatureSpec::CatCol> *&cats) const override {
		for (const auto &sc : features.self_cols) {
			numeric.push_back(sc.name);
		}
		cats = &features.cat_cols;
	}

	double TreeValue(int32_t root, const float *x) const {
		int32_t n = root;
		while (nodes[(size_t)n].feature >= 0) {
			const Node &nd = nodes[(size_t)n];
			n = x[nd.feature] <= nd.threshold ? nd.left : nd.right;
		}
		return nodes[(size_t)n].value;
	}
	double Raw(const float *x) const {
		double s = base_score;
		for (int32_t r : roots) {
			s += TreeValue(r, x);
		}
		return s;
	}
	void Score(const ScoreContext &ctx, const std::vector<size_t> &rows, std::vector<double> &out) const override {
		out.assign(rows.size(), 0.0);
		for (size_t i = 0; i < rows.size(); i++) {
			if (ctx.cancelled && (i & 0xFFFF) == 0) {
				ctx.cancelled();
			}
			const Example &e = ctx.ds.examples[rows[i]];
			out[i] = ctx.target.Decode(Raw(ctx.ds.Row(rows[i])), e.base);
		}
	}

	struct Bin {
		double g = 0, h = 0;
		uint32_t c = 0;
	};
	struct Split {
		double gain = 0;
		int feature = -1;
		int bin = -1;
	};
	struct Leaf {
		size_t begin = 0, end = 0;
		int32_t node = -1;
		std::vector<Bin> hist;
		Split best;
		double g = 0, h = 0;
	};

	void Fit(const FitContext &ctx, TrainReport &rep) override {
		const Dataset &ds = ctx.ds;
		const Statement &stmt = ctx.stmt;
		const bool binary = ctx.target.classification;
		const int width = ctx.features.width;
		const std::vector<size_t> &tr = ctx.train, &va = ctx.val, &te = ctx.test;
		const int max_trees = (int)stmt.options.Num("TREES", 1000);
		const int max_leaves = (int)stmt.options.Num("LEAVES", 31);
		const double lr = stmt.options.Num("LR", 0.05);
		const double lambda = 1.0;
		const int patience = 50;
		const double subsample = stmt.options.Num("SUBSAMPLE", 0.8);
		const double colsample = stmt.options.Num("COLSAMPLE", 0.5);
		const double huber = stmt.options.Num("HUBER", 1.0);
		const std::vector<float> weight = RecencyWeights(ds, tr, stmt.options.Num("RECENCY", 0.0));
		const size_t n = tr.size();
		const size_t min_leaf = stmt.options.Has("MIN_LEAF") ? (size_t)stmt.options.Num("MIN_LEAF", 20)
		                                                     : std::max<size_t>(5, std::min<size_t>(100, n / 100));
		std::mt19937_64 rng(ctx.seed);
		auto uniform = [&rng]() { return double(rng() >> 11) * (1.0 / 9007199254740992.0); };
		std::vector<uint8_t> use_feature((size_t)width, 1);
		rep.width = width;
		nodes.clear();
		roots.clear();
		if (n == 0 || width == 0) {
			return;
		}

		std::vector<std::vector<float>> cuts((size_t)width);
		const size_t stride = std::max<size_t>(1, n / 200000);
		ParallelFor((size_t)width, 1, [&](size_t f0, size_t f1) {
			std::vector<float> v;
			for (int f = (int)f0; f < (int)f1; f++) {
				v.clear();
				for (size_t i = 0; i < n; i += stride) {
					v.push_back(ds.Row(tr[i])[f]);
				}
				std::sort(v.begin(), v.end());
				v.erase(std::unique(v.begin(), v.end()), v.end());
				std::vector<float> &c = cuts[(size_t)f];
				if (v.size() <= 256) {
					c.assign(v.begin(), v.empty() ? v.end() : v.end() - 1);
				} else {
					for (int q = 1; q < 256; q++) {
						const float x = v[v.size() * (size_t)q / 256];
						if (c.empty() || x > c.back()) {
							c.push_back(x);
						}
					}
				}
			}
		});
		std::vector<uint8_t> bins(n * (size_t)width);
		ParallelFor(n, 4096, [&](size_t i0, size_t i1) {
			for (size_t i = i0; i < i1; i++) {
				const float *x = ds.Row(tr[i]);
				uint8_t *b = &bins[i * (size_t)width];
				for (int f = 0; f < width; f++) {
					const std::vector<float> &c = cuts[(size_t)f];
					b[f] = (uint8_t)(std::lower_bound(c.begin(), c.end(), x[f]) - c.begin());
				}
			}
		});

		// A bin stands for its value only when no value is NaN: a NaN bins low but a tree sends it right.
		std::atomic<bool> any_nan {false};
		ParallelFor(n, 16384, [&](size_t i0, size_t i1) {
			for (size_t i = i0; i < i1 && !any_nan.load(std::memory_order_relaxed); i++) {
				const float *x = ds.Row(tr[i]);
				for (int f = 0; f < width; f++) {
					if (std::isnan(x[f])) {
						any_nan.store(true, std::memory_order_relaxed);
						break;
					}
				}
			}
		});
		const bool rows_have_nan = any_nan.load();
		std::vector<uint8_t> node_bin;
		std::vector<float> y(n);
		double ysum = 0;
		for (size_t i = 0; i < n; i++) {
			const double l = ds.examples[tr[i]].label;
			y[i] = (float)(binary ? (l > 0.5 ? 1.0 : 0.0) : ctx.target.Encode(l));
			ysum += y[i];
		}
		if (binary) {
			const double p = std::min(1.0 - 1e-6, std::max(1e-6, ysum / double(n)));
			base_score = std::log(p / (1.0 - p));
		} else {
			base_score = ysum / double(n);
		}
		std::vector<double> F(n, base_score);
		std::vector<double> fva(va.size(), base_score);
		std::vector<float> g(n), h(n);
		std::vector<uint32_t> idx(n);
		std::vector<double> scores;

		const size_t hist_size = (size_t)width * 256;
		const size_t max_blocks =
		    std::max<size_t>(1, std::min<size_t>(64, (size_t(256) << 20) / (hist_size * sizeof(Bin))));
		std::vector<Bin> partial;
		std::vector<uint32_t> active;
		auto accumulate = [&](Bin *hb, size_t k0, size_t k1) {
			const uint32_t *act = active.data();
			const size_t na = active.size();
			for (size_t k = k0; k < k1; k++) {
				const uint32_t i = idx[k];
				const uint8_t *b = &bins[(size_t)i * (size_t)width];
				const double gi = g[i], hi = h[i];
				for (size_t a = 0; a < na; a++) {
					const uint32_t f = act[a];
					Bin &bb = hb[(size_t)f * 256 + b[f]];
					bb.g += gi;
					bb.h += hi;
					bb.c++;
				}
			}
		};
		// Blocks are cut by row count alone and summed in block order, so the trees do not depend on the thread count.
		auto build_hist = [&](Leaf &lf) {
			lf.hist.assign(hist_size, Bin());
			const size_t rows = lf.end - lf.begin;
			const size_t blocks = std::min(max_blocks, (rows + 16383) / 16384);
			if (blocks <= 1) {
				accumulate(lf.hist.data(), lf.begin, lf.end);
				return;
			}
			partial.resize(blocks * hist_size);
			ParallelFor(blocks, 1, [&](size_t b0, size_t b1) {
				for (size_t blk = b0; blk < b1; blk++) {
					Bin *hb = &partial[blk * hist_size];
					std::fill(hb, hb + hist_size, Bin());
					accumulate(hb, lf.begin + rows * blk / blocks, lf.begin + rows * (blk + 1) / blocks);
				}
			});
			ParallelFor(hist_size, 4096, [&](size_t j0, size_t j1) {
				for (size_t j = j0; j < j1; j++) {
					Bin sum;
					for (size_t blk = 0; blk < blocks; blk++) {
						const Bin &pb = partial[blk * hist_size + j];
						sum.g += pb.g;
						sum.h += pb.h;
						sum.c += pb.c;
					}
					lf.hist[j] = sum;
				}
			});
		};
		std::vector<uint32_t> idx_tmp(n);
		auto partition = [&](size_t begin, size_t end, int f, uint8_t b) {
			const size_t rows = end - begin;
			const size_t blocks = std::max<size_t>(1, std::min<size_t>(256, rows / 65536));
			if (blocks <= 1) {
				return (size_t)(std::stable_partition(idx.data() + begin, idx.data() + end,
				                                      [&](uint32_t i) {
					                                      return bins[(size_t)i * (size_t)width + (size_t)f] <= b;
				                                      }) -
				                idx.data());
			}
			std::vector<size_t> lefts(blocks), left_at(blocks), right_at(blocks);
			ParallelFor(blocks, 1, [&](size_t b0, size_t b1) {
				for (size_t blk = b0; blk < b1; blk++) {
					size_t c = 0;
					for (size_t k = begin + rows * blk / blocks; k < begin + rows * (blk + 1) / blocks; k++) {
						c += bins[(size_t)idx[k] * (size_t)width + (size_t)f] <= b;
					}
					lefts[blk] = c;
				}
			});
			size_t total_left = 0;
			for (size_t blk = 0; blk < blocks; blk++) {
				left_at[blk] = begin + total_left;
				total_left += lefts[blk];
			}
			size_t right_seen = 0;
			for (size_t blk = 0; blk < blocks; blk++) {
				right_at[blk] = begin + total_left + right_seen;
				right_seen += rows * (blk + 1) / blocks - rows * blk / blocks - lefts[blk];
			}
			ParallelFor(blocks, 1, [&](size_t b0, size_t b1) {
				for (size_t blk = b0; blk < b1; blk++) {
					size_t l = left_at[blk], r = right_at[blk];
					for (size_t k = begin + rows * blk / blocks; k < begin + rows * (blk + 1) / blocks; k++) {
						const uint32_t i = idx[k];
						if (bins[(size_t)i * (size_t)width + (size_t)f] <= b) {
							idx_tmp[l++] = i;
						} else {
							idx_tmp[r++] = i;
						}
					}
				}
			});
			std::copy(idx_tmp.begin() + (std::ptrdiff_t)begin, idx_tmp.begin() + (std::ptrdiff_t)end,
			          idx.begin() + (std::ptrdiff_t)begin);
			return begin + total_left;
		};
		std::vector<Split> per_feature((size_t)width);
		auto find_split = [&](Leaf &lf) {
			lf.best = Split();
			const size_t cnt = lf.end - lf.begin;
			if (cnt < 2 * min_leaf) {
				return;
			}
			const double parent = lf.g * lf.g / (lf.h + lambda);
			ParallelFor((size_t)width, 32, [&](size_t f0, size_t f1) {
				for (size_t f = f0; f < f1; f++) {
					Split &best = per_feature[f];
					best = Split();
					const size_t nb = cuts[f].size();
					if (nb == 0 || !use_feature[f]) {
						continue;
					}
					const Bin *hb = &lf.hist[f * 256];
					double gl = 0, hl = 0;
					size_t cl = 0;
					for (size_t b = 0; b < nb; b++) {
						gl += hb[b].g;
						hl += hb[b].h;
						cl += hb[b].c;
						if (cl < min_leaf) {
							continue;
						}
						if (cnt - cl < min_leaf) {
							break;
						}
						const double gr = lf.g - gl, hr = lf.h - hl;
						const double gain = gl * gl / (hl + lambda) + gr * gr / (hr + lambda) - parent;
						if (gain > best.gain) {
							best.gain = gain;
							best.feature = (int)f;
							best.bin = (int)b;
						}
					}
				}
			});
			for (int f = 0; f < width; f++) {
				if (per_feature[(size_t)f].gain > lf.best.gain) {
					lf.best = per_feature[(size_t)f];
				}
			}
		};

		const size_t ntr_val = va.size();
		double best_val = -std::numeric_limits<double>::infinity();
		size_t best_trees = 0;
		int since_best = 0;
		for (int t = 0; t < max_trees; t++) {
			if (ctx.cancelled) {
				ctx.cancelled();
			}
			ParallelFor(n, 16384, [&](size_t i0, size_t i1) {
				for (size_t i = i0; i < i1; i++) {
					if (binary) {
						const double p = 1.0 / (1.0 + std::exp(-F[i]));
						g[i] = (float)((p - y[i]) * weight[tr[i]]);
						h[i] = (float)(std::max(p * (1.0 - p), 1e-6) * weight[tr[i]]);
					} else {
						const double d = F[i] - y[i];
						g[i] = (float)((d > huber ? huber : (d < -huber ? -huber : d)) * weight[tr[i]]);
						h[i] = weight[tr[i]];
					}
				}
			});
			size_t sampled = 0;
			for (size_t i = 0; i < n; i++) {
				if (subsample >= 1.0 || uniform() < subsample) {
					idx[sampled++] = (uint32_t)i;
				}
			}
			if (colsample < 1.0) {
				bool any = false;
				for (int f = 0; f < width; f++) {
					use_feature[(size_t)f] = uniform() < colsample ? 1 : 0;
					any = any || use_feature[(size_t)f];
				}
				if (!any) {
					use_feature[(size_t)(rng() % (uint64_t)width)] = 1;
				}
			}
			// Only these histograms are ever read: find_split skips the rest.
			active.clear();
			for (int f = 0; f < width; f++) {
				if (use_feature[(size_t)f] && !cuts[(size_t)f].empty()) {
					active.push_back((uint32_t)f);
				}
			}
			const int32_t root = (int32_t)nodes.size();
			nodes.push_back(Node());
			node_bin.resize(nodes.size());
			roots.push_back(root);
			std::vector<Leaf> leaves(1);
			Leaf &r0 = leaves[0];
			r0.begin = 0;
			r0.end = sampled;
			r0.node = root;
			for (size_t k = 0; k < sampled; k++) {
				r0.g += g[idx[k]];
				r0.h += h[idx[k]];
			}
			build_hist(r0);
			find_split(r0);
			while ((int)leaves.size() < max_leaves) {
				int pick = -1;
				for (size_t l = 0; l < leaves.size(); l++) {
					if (leaves[l].best.feature >= 0 && (pick < 0 || leaves[l].best.gain > leaves[(size_t)pick].best.gain)) {
						pick = (int)l;
					}
				}
				if (pick < 0) {
					break;
				}
				if (ctx.cancelled) {
					ctx.cancelled();
				}
				Leaf parent = std::move(leaves[(size_t)pick]);
				const int f = parent.best.feature;
				const int b = parent.best.bin;
				const size_t mid = partition(parent.begin, parent.end, f, (uint8_t)b);
				Leaf left, right;
				left.begin = parent.begin;
				left.end = mid;
				right.begin = left.end;
				right.end = parent.end;
				Node &pn = nodes[(size_t)parent.node];
				pn.feature = f;
				pn.threshold = cuts[(size_t)f][(size_t)b];
				node_bin[(size_t)parent.node] = (uint8_t)b;
				pn.left = (int32_t)nodes.size();
				pn.right = pn.left + 1;
				left.node = pn.left;
				right.node = pn.right;
				nodes.push_back(Node());
				nodes.push_back(Node());
				node_bin.resize(nodes.size());
				Leaf &small = (left.end - left.begin) <= (right.end - right.begin) ? left : right;
				Leaf &large = (&small == &left) ? right : left;
				build_hist(small);
				large.hist = std::move(parent.hist);
				ParallelFor(large.hist.size(), 16384, [&](size_t k0, size_t k1) {
					for (size_t k = k0; k < k1; k++) {
						large.hist[k].g -= small.hist[k].g;
						large.hist[k].h -= small.hist[k].h;
						large.hist[k].c -= small.hist[k].c;
					}
				});
				for (size_t k = small.begin; k < small.end; k++) {
					small.g += g[idx[k]];
					small.h += h[idx[k]];
				}
				large.g = parent.g - small.g;
				large.h = parent.h - small.h;
				find_split(left);
				find_split(right);
				leaves[(size_t)pick] = std::move(left);
				leaves.push_back(std::move(right));
			}
			for (Leaf &lf : leaves) {
				const float v = (float)(-lf.g / (lf.h + lambda) * lr);
				nodes[(size_t)lf.node].value = v;
				if (sampled == n) {
					for (size_t k = lf.begin; k < lf.end; k++) {
						F[idx[k]] += v;
					}
				}
			}
			if (sampled < n) {
				ParallelFor(n, 16384, [&](size_t i0, size_t i1) {
					for (size_t i = i0; i < i1; i++) {
						if (rows_have_nan) {
							F[i] += TreeValue(root, ds.Row(tr[i]));
							continue;
						}
						const uint8_t *bi = &bins[i * (size_t)width];
						int32_t nd = root;
						while (nodes[(size_t)nd].feature >= 0) {
							const Node &node = nodes[(size_t)nd];
							nd = bi[node.feature] <= node_bin[(size_t)nd] ? node.left : node.right;
						}
						F[i] += nodes[(size_t)nd].value;
					}
				});
			}
			rep.epochs_run = t + 1;
			if (ntr_val == 0) {
				best_trees = roots.size();
				continue;
			}
			scores.assign(ntr_val, 0.0);
			ParallelFor(ntr_val, 16384, [&](size_t i0, size_t i1) {
				for (size_t i = i0; i < i1; i++) {
					fva[i] += TreeValue(root, ds.Row(va[i]));
					scores[i] = ctx.target.Decode(fva[i], ds.examples[va[i]].base);
				}
			});
			const double m = FoldMetric(ds, va, scores, ctx.target);
			if (!std::isnan(m) && m > best_val) {
				best_val = m;
				best_trees = roots.size();
				since_best = 0;
			} else if (++since_best >= patience) {
				break;
			}
		}
		rep.best_iters = (int)best_trees;
		if (std::isfinite(best_val) && best_trees < roots.size()) {
			nodes.resize((size_t)roots[best_trees]);
			roots.resize(best_trees);
		}
		if (std::isfinite(best_val)) {
			rep.val_metric = binary ? best_val : -best_val;
		}
		if (!te.empty()) {
			scores.assign(te.size(), 0.0);
			for (size_t i = 0; i < te.size(); i++) {
				scores[i] = ctx.target.Decode(Raw(ds.Row(te[i])), ds.examples[te[i]].base);
			}
			ReportTest(ds, te, scores, ctx.target, rep);
		}
	}
};

} // namespace pql
