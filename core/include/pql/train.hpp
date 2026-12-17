// train.hpp — TRAIN MODEL: from a statement and a database to a trained model.
//
// Part of PQL; include "pql/pql.hpp", which brings in every part in order.
#pragma once

#include "pql/mlp.hpp"
#include "pql/sage.hpp"
#include "pql/metrics.hpp"

namespace pql {

// ===========================================================================
// 13. Training
// ===========================================================================

struct TrainChunks {
	std::function<void(double train_cutoff)> prepare;
	MomentsSource moments;
	TieSource ties;
	std::function<Dataset(const FeatureSpec &spec, int anchor_col, const MatrixSpill &spill)> collect;
};

inline void RefitOnValidation(const Database &db, const Frame &entity, const Statement &chosen, Model &model,
                              const Dataset &ds, const std::vector<size_t> &tr, const std::vector<size_t> &va,
                              const std::vector<size_t> &te, int anchor_col, int target_col, double train_cutoff,
                              uint64_t seed, const CancelCheck &cancelled, TrainReport &rep);

// Every row is scored by the fold model chosen by its text, which never saw that text, so training rows and new rows share one distribution.
inline void FitTextCols(const Database &db, const Frame &entity, FeatureSpec &spec, Dataset &ds,
                        const std::vector<size_t> &tr, bool binary, uint64_t seed) {
	if (spec.text_cols.empty() || tr.empty()) {
		return;
	}
	const size_t nex = ds.examples.size();
	double lmu = 0, lsd = 1;
	if (!binary) {
		double s1 = 0, s2 = 0;
		for (size_t i : tr) {
			s1 += ds.examples[i].label;
			s2 += ds.examples[i].label * ds.examples[i].label;
		}
		lmu = s1 / double(tr.size());
		const double var = tr.size() > 1 ? (s2 - double(tr.size()) * lmu * lmu) / double(tr.size() - 1) : 0.0;
		lsd = var > 1e-18 ? std::sqrt(var) : 1.0;
	}
	const size_t first = (size_t)spec.width - spec.text_cols.size();
	size_t slot = first;
	std::vector<uint8_t> keep(spec.text_cols.size(), 0);
	for (auto &tc : spec.text_cols) {
		tc.frame = nullptr;
		tc.via.clear();
		if (!tc.via_table.empty()) {
			tc.via = ViaRows(db, entity, tc.via_table, tc.via_key);
			tc.frame = &db.At(tc.via_table);
		}
		const Frame &src = tc.frame ? *tc.frame : entity;
		tc.index = src.Find(tc.name);
		const Column &col = src.columns[(size_t)tc.index];
		std::vector<int32_t> doc_of(std::max<size_t>(1, col.dict.values.size()), -1);
		std::vector<uint32_t> codes, ex_doc(nex);
		for (size_t i = 0; i < nex; i++) {
			uint32_t r = ds.examples[i].entity_row;
			if (tc.frame) {
				r = tc.via[r];
			}
			const uint32_t code = (r == UINT32_MAX || !col.valid[r] || col.code[r] >= doc_of.size()) ? 0u : col.code[r];
			if (doc_of[code] < 0) {
				doc_of[code] = (int32_t)codes.size();
				codes.push_back(code);
			}
			ex_doc[i] = (uint32_t)doc_of[code];
		}
		const size_t nd = codes.size();
		std::vector<double> y(nd, 0.0), n(nd, 0.0);
		for (size_t i : tr) {
			const double l = ds.examples[i].label;
			y[ex_doc[i]] += binary ? l : (l - lmu) / lsd;
			n[ex_doc[i]] += 1;
		}
		std::vector<std::vector<uint32_t>> terms(nd);
		ParallelFor(nd, 256, [&](size_t b, size_t e) {
			for (size_t d = b; d < e; d++) {
				TextTerms(FeatureSpec::TextCol::Text(col, codes[d]), terms[d]);
				std::sort(terms[d].begin(), terms[d].end());
			}
		});
		std::vector<uint32_t> df(kTextBuckets, 0);
		double ntrain = 0;
		for (size_t d = 0; d < nd; d++) {
			if (n[d] <= 0) {
				continue;
			}
			ntrain += 1;
			y[d] /= n[d];
			for (size_t j = 0; j < terms[d].size(); j++) {
				if (j == 0 || terms[d][j] != terms[d][j - 1]) {
					df[terms[d][j]]++;
				}
			}
		}
		// Counted as if the document were not in the corpus: a word only it has then weighs what an unseen word weighs in a new row.
		tc.idf.assign(kTextBuckets, 0.0f);
		for (uint32_t b = 0; b < kTextBuckets; b++) {
			tc.idf[b] = float(std::log((1.0 + ntrain) / (1.0 + (df[b] > 0 ? df[b] - 1 : 0))) + 1.0);
		}
		std::vector<TextDoc> docs(nd);
		std::vector<uint8_t> fold(nd);
		ParallelFor(nd, 256, [&](size_t b, size_t e) {
			for (size_t d = b; d < e; d++) {
				TextVector(terms[d], tc.idf, docs[d]);
				std::vector<uint32_t>().swap(terms[d]);
				fold[d] = (uint8_t)(TextStringHash(FeatureSpec::TextCol::Text(col, codes[d])) % kTextFolds);
			}
		});
		tc.w.assign((size_t)kTextFolds * kTextBuckets, 0.0f);
		tc.bias.assign(kTextFolds, 0.0f);
		ParallelFor(kTextFolds, 1, [&](size_t b, size_t e) {
			for (size_t k = b; k < e; k++) {
				std::vector<uint32_t> use;
				for (size_t d = 0; d < nd; d++) {
					if (n[d] > 0 && fold[d] != k) {
						use.push_back((uint32_t)d);
					}
				}
				std::vector<float> wk;
				FitTextLinear(docs, y, n, use, binary, seed + k, wk, tc.bias[k]);
				std::copy(wk.begin(), wk.end(), tc.w.begin() + (std::ptrdiff_t)(k * kTextBuckets));
			}
		});
		std::vector<double> score(nd);
		for (size_t d = 0; d < nd; d++) {
			score[d] = TextDot(docs[d], tc.w.data() + fold[d] * kTextBuckets, tc.bias[fold[d]]);
		}
		// A name or a code scores near noise out of fold, since its fold model never saw it; such a column only adds noise.
		double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, ndt = 0;
		for (size_t d = 0; d < nd; d++) {
			if (n[d] > 0) {
				sx += score[d];
				sy += y[d];
				sxx += score[d] * score[d];
				syy += y[d] * y[d];
				sxy += score[d] * y[d];
				ndt += 1;
			}
		}
		const double cov = sxy - sx * sy / ndt, vx = sxx - sx * sx / ndt, vy = syy - sy * sy / ndt;
		const double r = vx > 0 && vy > 0 ? cov / std::sqrt(vx * vy) : 0.0;
		if (r * std::sqrt(ndt) < 3.0) {
			slot++;
			continue;
		}
		keep[(size_t)(&tc - spec.text_cols.data())] = 1;
		double s1 = 0, s2 = 0;
		for (size_t i : tr) {
			s1 += score[ex_doc[i]];
			s2 += score[ex_doc[i]] * score[ex_doc[i]];
		}
		tc.mu = s1 / double(tr.size());
		const double var = tr.size() > 1 ? (s2 - double(tr.size()) * tc.mu * tc.mu) / double(tr.size() - 1) : 0.0;
		tc.sd = var > 1e-18 ? std::sqrt(var) : 1.0;
		for (size_t i = 0; i < nex; i++) {
			ds.x[i * (size_t)ds.width + slot] = float((score[ex_doc[i]] - tc.mu) / tc.sd);
		}
		tc.Resolve(col);
		slot++;
	}
	if (std::find(keep.begin(), keep.end(), 0) == keep.end()) {
		return;
	}
	std::vector<size_t> cols;
	for (size_t c = 0; c < (size_t)ds.width; c++) {
		if (c < first || keep[c - first]) {
			cols.push_back(c);
		}
	}
	const size_t old_width = (size_t)ds.width;
	for (size_t i = 0; i < nex; i++) {
		for (size_t j = 0; j < cols.size(); j++) {
			ds.x[i * cols.size() + j] = ds.x[i * old_width + cols[j]];
		}
	}
	ds.x.Shrink(nex * cols.size());
	ds.width = (int)cols.size();
	std::vector<FeatureSpec::TextCol> kept;
	for (size_t t = 0; t < spec.text_cols.size(); t++) {
		if (keep[t]) {
			kept.push_back(std::move(spec.text_cols[t]));
		}
	}
	spec.text_cols = std::move(kept);
	spec.ComputeWidth();
}

inline TrainReport TrainModelOnce(const Database &db, const Statement &stmt, Model &model,
                                  const CancelCheck &cancelled = CancelCheck(), const TrainChunks *chunks = nullptr,
                                  const MatrixSpill &spill = MatrixSpill()) {
	TrainReport rep;
	const Frame &entity = db.At(stmt.entity_table);
	const int anchor_col = ResolveAnchorColumn(entity, stmt);
	const bool forecast = IsForecast(stmt.target.kind);
	// Qualifiers are checked once, up front, against the relation each filter is
	// actually evaluated on.
	ValidateFilterScope(stmt.filter.get(), entity, stmt.entity_alias, "WHERE");
	if (forecast && stmt.target.filter && stmt.target.target_table != "*" && db.Find(stmt.target.target_table) >= 0) {
		ValidateFilterScope(stmt.target.filter.get(), db.At(stmt.target.target_table), "", "inner WHERE");
	}
	const int target_col = forecast ? -1 : entity.Find(stmt.target.ref.name);

	// A text target would be regressed as an arbitrary dictionary code.
	if (!forecast && target_col >= 0 && entity.columns[(size_t)target_col].type == ColType::CATEGORY) {
		throw std::runtime_error("pql: '" + stmt.target.ref.ToString() +
		                         "' is text; PQL predicts numeric and boolean attributes only");
	}
	const int max_mean_cols = (int)stmt.options.Num("MEAN_COLS", 3);
	// Work out where training ends before fitting normalisation, so the statistics
	// never see the validation or test folds. Derived from the anchors directly,
	// which is cheap and needs no features.
	double train_cutoff = std::numeric_limits<double>::infinity();
	if (stmt.every.present && forecast) {
		// The grid is uniform, so the 60% point of the child table's span is the
		// same boundary the split will land on.
		int tl = -1;
		for (size_t l = 0; l < db.links.size(); l++) {
			if (ToUpper(db.links[l].parent_table) == ToUpper(entity.name) &&
			    ToUpper(db.links[l].child_table) == ToUpper(stmt.target.target_table)) {
				tl = (int)l;
				break;
			}
		}
		if (tl >= 0 && db.links[(size_t)tl].dated) {
			const Frame &tf = db.At(stmt.target.target_table);
			const Link &tlk = db.links[(size_t)tl];
			double lo = std::numeric_limits<double>::infinity(), hi = -lo;
			for (size_t r = 0; r < tf.nrows; r++) {
				const double t = tlk.Time((uint32_t)r);
				if (std::isfinite(t)) {
					lo = std::min(lo, t);
					hi = std::max(hi, t);
				}
			}
			if (std::isfinite(lo) && hi > lo) {
				train_cutoff = lo + (hi - lo) * 0.6;
			}
		}
	} else if (anchor_col >= 0) {
		if (stmt.split.present) {
			train_cutoff = stmt.split.validate_from.number;
		} else {
			std::vector<double> anchors;
			anchors.reserve(entity.nrows);
			const Column &ac = entity.columns[(size_t)anchor_col];
			for (size_t r = 0; r < entity.nrows; r++) {
				if (ac.valid[r] && EvalFilter(stmt.filter.get(), entity, r)) {
					anchors.push_back(ac.num[r]);
				}
			}
			if (anchors.size() > 10) {
				std::sort(anchors.begin(), anchors.end());
				train_cutoff = anchors[(anchors.size() * 6) / 10]; // matches the 60/20/20 default
			}
		}
	}
	ValidateExcluded(db, entity, stmt);
	if (chunks) {
		chunks->prepare(train_cutoff);
	}
	model.features = FitFeatureSpec(db, entity, stmt, anchor_col, target_col, max_mean_cols,
	                                (int)stmt.options.Num("MAX_CATEGORIES", 16), train_cutoff,
	                                chunks ? &chunks->moments : nullptr, chunks ? &chunks->ties : nullptr);
	Dataset ds;
	if (chunks) {
		ds = chunks->collect(model.features, anchor_col, spill);
	} else {
		const AggCache cache = BuildAggCache(db, model.features);
		ds = CollectExamples(db, stmt, model.features, cache, anchor_col, true, nullptr, spill);
	}
	if (ds.examples.empty()) {
		if (ds.censored > 0) {
			throw std::runtime_error("pql: all " + std::to_string(ds.censored) +
			                         " candidate rows were dropped because their label window ends after the last "
			                         "row of '" +
			                         stmt.target.target_table +
			                         "'. Use a shorter HORIZON or anchors further from the end of the data.");
		}
		throw std::runtime_error("pql: no training rows matched; check WHERE and AT");
	}
	if (model.features.width == 0) {
		throw std::runtime_error("pql: no usable features for '" + entity.name +
		                         "'; it has no numeric columns and no linked child tables");
	}
	for (const auto &la : model.features.link_aggs) {
		if (db.links[(size_t)la.link].duplicate_parent_keys) {
			throw std::runtime_error("pql: '" + db.links[(size_t)la.link].parent_table +
			                         "' has duplicate key values, so child rows cannot be attributed to one row. "
			                         "Give it a unique key (a panel needs a synthetic id).");
		}
	}

	// Deliberately NOT decided here: the fold split happens first, so the task
	// type cannot be chosen by test-fold values, and a COUNT whose labels merely
	// happen to be 0/1 must not silently become a probability capped at 1.
	bool binary = false;
	// Residual only helps a real forecast; an attribute has no "previous window".
	model.spec_stmt = stmt;

	// Temporal split. Without an explicit SPLIT, hold out the latest 20% by
	// anchor so validation is always forward in time, never a random shuffle.
	std::vector<size_t> tr, va, te;
	SplitByAnchor(ds, stmt, tr, va, te);
	// Now that the folds exist, decide the task type from training labels alone.
	{
		const bool countish = stmt.target.kind == TargetKind::COUNT || stmt.target.kind == TargetKind::SUM ||
		                      stmt.target.kind == TargetKind::AVG || stmt.target.kind == TargetKind::MIN ||
		                      stmt.target.kind == TargetKind::MAX;
		binary = !countish;
		if (binary) {
			for (size_t i : tr) {
				const double v = ds.examples[i].label;
				if (v != 0.0 && v != 1.0) {
					binary = false;
					break;
				}
			}
		}
	}
	model.target.classification = binary;
	model.target.rmse = !binary && ToUpper(stmt.options.Str("METRIC", "mae")) == "RMSE";
	rep.metric_name = binary ? "auroc" : (model.target.rmse ? "rmse" : "mae");
	// Residual only helps a real forecast; an attribute has no "previous window".
	model.target.residual = forecast && !binary;
	model.target.nonnegative = stmt.target.kind == TargetKind::COUNT || stmt.target.kind == TargetKind::EXISTS;
	if (model.target.residual) {
		for (auto &e : ds.examples) {
			e.label -= e.base;
		}
	}
	// LOG_TARGET fits a skewed non-negative attribute on log1p(label). The loss
	// is Huber, which fits the median, and a median survives a monotone
	// transform, so the de-transformed prediction is still the median the MAE
	// metric wants. Attribute targets only: a residual over persistence can be
	// negative.
	model.target.log_target = !binary && !model.target.residual && stmt.options.Num("LOG_TARGET", 0) > 0.5;
	if (model.target.log_target) {
		for (const auto &e : ds.examples) {
			if (e.has_label && e.label < 0.0) {
				throw std::runtime_error("pql: LOG_TARGET needs a non-negative target");
			}
		}
	}
	if (tr.empty()) {
		// Falling back to "train on everything" here would report a test metric
		// measured on the training rows, which reads as a great result.
		throw std::runtime_error("pql: SPLIT leaves no training rows (every anchor is at or after VALIDATE FROM). "
		                         "Check the split boundaries against the anchor column's range.");
	}
	if (binary) {
		// One class cannot be separated from nothing: the fit is a constant and
		// every metric is undefined. This used to train silently and report NULLs.
		size_t pos = 0;
		for (size_t i : tr) {
			pos += ds.examples[i].label > 0.5 ? 1 : 0;
		}
		if (pos == 0 || pos == tr.size()) {
			throw std::runtime_error(std::string("pql: the target has ") +
			                         (pos == 0 ? "no positives" : "no negatives") + " in the training fold (" +
			                         std::to_string(tr.size()) +
			                         " rows), so there is nothing to separate. Check the "
			                         "target, its inner WHERE, and the HORIZON.");
		}
	}

	auto standardize = [&](Target &t) {
		double sum = 0;
		for (size_t i : tr) {
			sum += t.Scale(ds.examples[i].label);
		}
		t.mean = tr.empty() ? 0 : sum / double(tr.size());
		double var = 0;
		for (size_t i : tr) {
			const double d = t.Scale(ds.examples[i].label) - t.mean;
			var += d * d;
		}
		const double sd = tr.size() > 1 ? std::sqrt(var / double(tr.size() - 1)) : 1.0;
		t.sd = sd > 1e-9 ? sd : 1.0;
	};
	bool log_allowed = !binary && !model.target.residual;
	for (size_t i : tr) {
		log_allowed = log_allowed && ds.examples[i].label >= 0.0;
	}
	if (!binary) {
		standardize(model.target);
		if (!tr.empty()) {
			double lo = std::numeric_limits<double>::infinity(), hi = -lo;
			for (size_t i : tr) {
				const double truth = model.target.Truth(ds.examples[i]);
				lo = std::min(lo, truth);
				hi = std::max(hi, truth);
			}
			model.target.lo = lo;
			model.target.hi = hi;
		}
	}

	const uint64_t seed = (uint64_t)stmt.options.Num("SEED", 42);
	FitTextCols(db, entity, model.features, ds, tr, binary, seed);
	if (ToUpper(stmt.options.Str("ARCH", "mlp")) == "AUTO") {
		bool have = false;
		Statement chosen = stmt;
		Target chosen_target = model.target;
		// Candidates are ranked on a sample, then only the winner sees every row: ranking needs far fewer rows than fitting.
		const size_t sample_rows = (size_t)stmt.options.Num("AUTO_SAMPLE", 1000000);
		std::vector<size_t> sampled_tr;
		if (sample_rows > 0 && tr.size() > sample_rows) {
			std::mt19937_64 pick(seed ^ 0x5bd1e995ULL);
			std::vector<size_t> order(tr.size());
			for (size_t i = 0; i < order.size(); i++) {
				order[i] = i;
			}
			for (size_t i = 0; i < sample_rows; i++) {
				std::swap(order[i], order[i + (size_t)(pick() % (uint64_t)(order.size() - i))]);
			}
			order.resize(sample_rows);
			std::sort(order.begin(), order.end());
			sampled_tr.reserve(sample_rows);
			for (size_t i : order) {
				sampled_tr.push_back(tr[i]);
			}
		}
		const std::vector<size_t> &rank_tr = sampled_tr.empty() ? tr : sampled_tr;
		for (const Statement &cand : AutoCandidates(stmt, !binary, log_allowed)) {
			Target t = model.target;
			if (!binary) {
				t.log_target = cand.options.Num("LOG_TARGET", 0) > 0.5;
				standardize(t);
			}
			TrainReport crep = rep;
			std::unique_ptr<Learner> learner = MakeLearner(cand);
			const FitContext cctx {db, entity,     cand,       model.features, ds, rank_tr, va,
			                       te, anchor_col, target_col, train_cutoff,   seed, t,       cancelled};
			learner->Fit(cctx, crep);
			const double v = crep.val_metric;
			const bool better = !std::isnan(v) && (!have || std::isnan(rep.val_metric) ||
			                                       (binary ? v > rep.val_metric : v < rep.val_metric));
			if (!have || better) {
				model.learner = std::move(learner);
				rep = crep;
				chosen = cand;
				chosen_target = t;
				have = true;
			}
		}
		model.target = chosen_target;
		if (!sampled_tr.empty()) {
			TrainReport full = rep;
			std::unique_ptr<Learner> learner = MakeLearner(chosen);
			const FitContext fctx {db, entity,     chosen,     model.features, ds,   tr,           va,
			                       te, anchor_col, target_col, train_cutoff,   seed, model.target, cancelled};
			learner->Fit(fctx, full);
			model.learner = std::move(learner);
			rep = full;
		}
		RefitOnValidation(db, entity, chosen, model, ds, tr, va, te, anchor_col, target_col, train_cutoff, seed,
		                  cancelled, rep);
	} else {
		model.learner = MakeLearner(stmt);
		const FitContext ctx {db, entity,     stmt,       model.features, ds,   tr,           va,
		                      te, anchor_col, target_col, train_cutoff,   seed, model.target, cancelled};
		model.learner->Fit(ctx, rep);
		RefitOnValidation(db, entity, stmt, model, ds, tr, va, te, anchor_col, target_col, train_cutoff, seed,
		                  cancelled, rep);
	}
	rep.n_train = tr.size();
	rep.n_val = va.size();
	rep.n_test = te.size();
	rep.n_censored = ds.censored;
	rep.n_no_anchor = ds.no_anchor;
	if (binary) {
		for (const auto &e : ds.examples) {
			rep.n_positives += (e.label > 0.5) ? 1 : 0;
		}
	}
	return rep;
}

// With ARCH = 'auto' and AUTO_STATS, the model is built with and without
// CHILD_STATS and validation keeps one: the extra columns help some tasks and
// only add noise on others.
inline TrainReport TrainModel(const Database &db, const Statement &stmt, Model &model,
                              const CancelCheck &cancelled = CancelCheck(), const TrainChunks *chunks = nullptr,
                              const MatrixSpill &spill = MatrixSpill()) {
	const bool choose_stats = ToUpper(stmt.options.Str("ARCH", "mlp")) == "AUTO" &&
	                          !stmt.options.Has("CHILD_STATS") && stmt.options.Num("AUTO_STATS", 0) > 0.5;
	if (!choose_stats) {
		return TrainModelOnce(db, stmt, model, cancelled, chunks, spill);
	}
	TrainReport best;
	bool have = false;
	for (int on = 0; on <= 1; on++) {
		Statement s = stmt;
		s.options.kv["CHILD_STATS"].kind = Literal::Kind::NUMBER;
		s.options.kv["CHILD_STATS"].number = on;
		Model m;
		m.name = model.name;
		m.spec_stmt = model.spec_stmt;
		m.table_schemas = model.table_schemas;
		TrainReport r = TrainModelOnce(db, s, m, cancelled, chunks, spill);
		const bool higher = r.metric_name == "auroc";
		const bool better = !std::isnan(r.val_metric) &&
		                    (!have || std::isnan(best.val_metric) ||
		                     (higher ? r.val_metric > best.val_metric : r.val_metric < best.val_metric));
		if (!have || better) {
			model = std::move(m);
			best = r;
			have = true;
		}
	}
	return best;
}

inline std::vector<Statement> AutoCandidates(const Statement &stmt, bool regression, bool log_allowed) {
	std::vector<Statement> out;
	const bool try_log = log_allowed && !stmt.options.Has("LOG_TARGET") && stmt.options.Num("AUTO_LOG", 0) > 0.5;
	// A tight threshold fits the median MAE scores: a wide win on skewed counts, a small loss on centred targets.
	const bool try_huber = regression && !stmt.options.Has("HUBER") && stmt.options.Num("AUTO_HUBER", 1) > 0.5;
	auto with = [&](const char *arch, double recency) {
		Statement s = stmt;
		s.options.kv["ARCH"].kind = Literal::Kind::STRING;
		s.options.kv["ARCH"].text = arch;
		if (!stmt.options.Has("RECENCY")) {
			s.options.kv["RECENCY"].kind = Literal::Kind::NUMBER;
			s.options.kv["RECENCY"].number = recency;
		}
		out.push_back(s);
		if (try_huber) {
			Statement tight = s;
			tight.options.kv["HUBER"].kind = Literal::Kind::NUMBER;
			tight.options.kv["HUBER"].number = 0.1;
			out.push_back(tight);
		}
		if (try_log) {
			s.options.kv["LOG_TARGET"].kind = Literal::Kind::NUMBER;
			s.options.kv["LOG_TARGET"].number = 1;
			out.push_back(s);
		}
	};
	with("mlp", 0.0);
	with("gbdt", 0.0);
	if (!stmt.options.Has("RECENCY")) {
		with("gbdt", 0.1);
	}
	return out;
}

// The chosen learner refitted on training and validation rows together, for as
// many epochs or trees as validation kept: the rows nearest the test period
// carry the most signal under drift. The reported validation metric stays the
// one the selection saw.
inline void RefitOnValidation(const Database &db, const Frame &entity, const Statement &chosen, Model &model,
                              const Dataset &ds, const std::vector<size_t> &tr, const std::vector<size_t> &va,
                              const std::vector<size_t> &te, int anchor_col, int target_col, double train_cutoff,
                              uint64_t seed, const CancelCheck &cancelled, TrainReport &rep) {
	if (chosen.options.Num("REFIT", 0) < 0.5 || va.empty() || rep.best_iters <= 0) {
		return;
	}
	Statement s = chosen;
	for (const char *key : {"EPOCHS", "TREES"}) {
		s.options.kv[key].kind = Literal::Kind::NUMBER;
		s.options.kv[key].number = rep.best_iters;
	}
	std::vector<size_t> all = tr;
	all.insert(all.end(), va.begin(), va.end());
	const std::vector<size_t> none;
	TrainReport rrep = rep;
	std::unique_ptr<Learner> learner = MakeLearner(s);
	const FitContext ctx {db, entity,     s,          model.features, ds,   all,          none,
	                      te, anchor_col, target_col, train_cutoff,   seed, model.target, cancelled};
	learner->Fit(ctx, rrep);
	model.learner = std::move(learner);
	rrep.val_metric = rep.val_metric;
	rrep.best_iters = rep.best_iters;
	rep = rrep;
}

inline std::unique_ptr<Learner> MakeLearner(const Statement &stmt) {
	const std::string arch = ToUpper(stmt.options.Str("ARCH", "mlp"));
	if (arch == "SAGE") {
		return std::unique_ptr<Learner>(new SageLearner());
	}
	if (arch == "GBDT") {
		return std::unique_ptr<Learner>(new GbdtLearner());
	}
	return std::unique_ptr<Learner>(new MlpLearner());
}

} // namespace pql
