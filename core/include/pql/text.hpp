#pragma once

#include <random>
#include "pql/parallel.hpp"

namespace pql {

static const int kTextBits = 18;
static const uint32_t kTextBuckets = 1u << kTextBits;
static const size_t kTextMaxBytes = 16384;
static const int kTextFolds = 5;

inline uint64_t TextMix(uint64_t h) {
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdULL;
	h ^= h >> 33;
	h *= 0xc4ceb9fe1a85ec53ULL;
	h ^= h >> 33;
	return h;
}

inline uint64_t TextStringHash(const std::string &s) {
	uint64_t h = 1469598103934665603ULL;
	for (unsigned char c : s) {
		h = (h ^ c) * 1099511628211ULL;
	}
	return TextMix(h);
}

inline bool TextWordByte(unsigned char c) {
	return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 128;
}

inline void TextTerms(const std::string &s, std::vector<uint32_t> &out) {
	out.clear();
	const size_t n = std::min(s.size(), kTextMaxBytes);
	uint64_t prev = 0;
	bool have_prev = false;
	size_t i = 0;
	while (i < n) {
		while (i < n && !TextWordByte((unsigned char)s[i])) {
			i++;
		}
		if (i >= n) {
			break;
		}
		uint64_t h = 1469598103934665603ULL;
		while (i < n && TextWordByte((unsigned char)s[i])) {
			unsigned char c = (unsigned char)s[i++];
			if (c >= 'A' && c <= 'Z') {
				c = (unsigned char)(c + 32);
			}
			h = (h ^ c) * 1099511628211ULL;
		}
		out.push_back((uint32_t)(TextMix(h) & (kTextBuckets - 1)));
		if (have_prev) {
			out.push_back((uint32_t)(TextMix(prev * 0x9e3779b97f4a7c15ULL + h) & (kTextBuckets - 1)));
		}
		prev = h;
		have_prev = true;
	}
}

struct TextDoc {
	std::vector<uint32_t> idx;
	std::vector<float> val;
};

inline void TextVector(std::vector<uint32_t> &terms, const std::vector<float> &idf, TextDoc &d) {
	d.idx.clear();
	d.val.clear();
	std::sort(terms.begin(), terms.end());
	double norm = 0;
	for (size_t i = 0; i < terms.size();) {
		size_t j = i;
		while (j < terms.size() && terms[j] == terms[i]) {
			j++;
		}
		const float v = (1.0f + std::log(float(j - i))) * idf[terms[i]];
		d.idx.push_back(terms[i]);
		d.val.push_back(v);
		norm += double(v) * v;
		i = j;
	}
	if (norm > 0) {
		const float inv = float(1.0 / std::sqrt(norm));
		for (float &v : d.val) {
			v *= inv;
		}
	}
}

inline double TextDot(const TextDoc &d, const float *w, float bias) {
	double s = bias;
	for (size_t i = 0; i < d.idx.size(); i++) {
		s += double(w[d.idx[i]]) * d.val[i];
	}
	return s;
}

inline void FitTextLinear(const std::vector<TextDoc> &docs, const std::vector<double> &y, const std::vector<double> &n,
                          const std::vector<uint32_t> &use, bool logistic, uint64_t seed, std::vector<float> &w,
                          float &bias) {
	w.assign(kTextBuckets, 0.0f);
	bias = 0;
	if (use.empty()) {
		return;
	}
	double total = 0, ysum = 0;
	for (uint32_t d : use) {
		total += n[d];
		ysum += n[d] * y[d];
	}
	const double mean_n = total / double(use.size());
	const double ybar = ysum / total;
	if (logistic) {
		const double p = std::min(std::max(ybar, 1e-6), 1 - 1e-6);
		bias = float(std::log(p / (1 - p)));
	} else {
		bias = float(ybar);
	}
	const float l2 = 1e-5f;
	std::vector<uint32_t> order = use;
	std::mt19937_64 rng(seed);
	for (int epoch = 0; epoch < 5; epoch++) {
		std::shuffle(order.begin(), order.end(), rng);
		const float lr = 1.0f / float(1 + epoch);
		for (uint32_t d : order) {
			const TextDoc &doc = docs[d];
			const double s = TextDot(doc, w.data(), bias);
			double err;
			if (logistic) {
				err = 1.0 / (1.0 + std::exp(-s)) - y[d];
			} else {
				err = std::min(3.0, std::max(-3.0, s - y[d]));
			}
			const float g = float(err * std::min(20.0, n[d] / mean_n));
			for (size_t i = 0; i < doc.idx.size(); i++) {
				const uint32_t b = doc.idx[i];
				w[b] -= lr * (g * doc.val[i] + l2 * w[b]);
			}
			bias -= 0.1f * lr * g;
		}
	}
}

} // namespace pql
