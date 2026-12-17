#pragma once

#include "pql/host.hpp"

#include <cmath>
#include <iomanip>
#include <map>
#include <sstream>
#include <set>

namespace pql {

struct SessionOptions {
	bool stable_shape = false;
	bool pin_model_schemas = false;
	bool push_entity_filter = true;
	size_t pushdown_max_keys = 100000;
	size_t train_chunk_rows = 2000000;
	size_t train_unindexed_chunk_rows = 5000000;
	MatrixSpill spill;
};

namespace session {

using host::FkInfo;
using host::OutColumn;
using host::OutType;
using host::OutValue;
using host::TableInfo;

inline bool Same(const std::string &a, const std::string &b) {
	return ToUpper(a) == ToUpper(b);
}

inline void CollectFilterColumns(const FilterNode *f, std::set<std::string> &out) {
	if (!f) {
		return;
	}
	if (f->kind == FilterNode::Kind::CMP) {
		if (!f->prediction) {
			out.insert(ToUpper(f->ref.name));
		}
		return;
	}
	for (const auto &c : f->children) {
		CollectFilterColumns(c.get(), out);
	}
}

inline void ResolveTemporalLiteral(host::Host &h, Literal &lit, const char *what) {
	if (lit.kind != Literal::Kind::STRING) {
		return;
	}
	double micros = 0;
	if (!h.ParseTimestamp(lit.text, micros)) {
		throw InputError(std::string("pql: ") + what + " value '" + lit.text + "' is not a timestamp");
	}
	lit.kind = Literal::Kind::NUMBER;
	lit.number = micros;
}

inline void ResolveFilterTimestamps(host::Host &h, FilterNode *f, const TableInfo *schema) {
	if (!f || !schema) {
		return;
	}
	if (f->kind != FilterNode::Kind::CMP) {
		for (auto &c : f->children) {
			ResolveFilterTimestamps(h, c.get(), schema);
		}
		return;
	}
	if (f->prediction) {
		return;
	}
	const std::string up = ToUpper(f->ref.name);
	for (size_t i = 0; i < schema->columns.size(); i++) {
		if (ToUpper(schema->columns[i]) != up) {
			continue;
		}
		if (schema->types[i] == ColType::TIMESTAMP) {
			for (auto &lit : f->values) {
				ResolveTemporalLiteral(h, lit, "timestamp comparison");
			}
		}
		return;
	}
}

inline void ResolveExprTimestamps(host::Host &h, Expr *e, const TableInfo *schema) {
	if (!e) {
		return;
	}
	for (auto &w : e->when) {
		ResolveFilterTimestamps(h, w.get(), schema);
	}
	for (auto &a : e->args) {
		ResolveExprTimestamps(h, a.get(), schema);
	}
}

inline void ResolveAggregateTimestamps(host::Host &h, OptAggregate &a, const TableInfo *schema) {
	ResolveFilterTimestamps(h, a.filter.get(), schema);
	ResolveExprTimestamps(h, a.expr.get(), schema);
}

inline const TableInfo *FindSchema(const std::vector<TableInfo> &schema, const std::string &name,
                                   const std::string &in_schema = std::string()) {
	for (const auto &t : schema) {
		if (Same(t.name, name) && (in_schema.empty() || Same(t.schema, in_schema))) {
			return &t;
		}
	}
	return nullptr;
}

inline std::vector<ForeignKey> ForeignKeysFromSchema(const std::vector<FkInfo> &declared,
                                                     const std::vector<TableInfo> &schema) {
	std::vector<ForeignKey> fks;
	for (const auto &d : declared) {
		if (d.child_columns.size() != 1 || d.parent_columns.size() != 1) {
			continue;
		}
		ForeignKey fk;
		fk.child_table = d.child_table;
		fk.child_column = d.child_columns[0];
		fk.parent_table = d.parent_table;
		fk.parent_column = d.parent_columns[0];
		fks.push_back(fk);
	}
	auto find_col = [&](const TableInfo &t, const std::string &up) -> int {
		for (size_t i = 0; i < t.columns.size(); i++) {
			if (ToUpper(t.columns[i]) == up) {
				return (int)i;
			}
		}
		return -1;
	};
	for (const auto &t : schema) {
		for (const auto &col : t.columns) {
			const std::string up = ToUpper(col);
			if (up.size() < 3 || up == "ID") {
				continue;
			}
			bool already = false;
			for (const auto &fk : fks) {
				if (ToUpper(fk.child_table) == ToUpper(t.name) && ToUpper(fk.child_column) == up) {
					already = true;
					break;
				}
			}
			if (already) {
				continue;
			}
			std::string stem;
			if (up.size() > 3 && up.compare(up.size() - 3, 3, "_ID") == 0) {
				stem = up.substr(0, up.size() - 3);
			} else if (up.compare(up.size() - 2, 2, "ID") == 0) {
				stem = up.substr(0, up.size() - 2);
			} else {
				continue;
			}
			for (const auto &other : schema) {
				if (ToUpper(other.name) == ToUpper(t.name)) {
					continue;
				}
				const std::string ot = ToUpper(other.name);
				std::vector<std::string> cands;
				cands.push_back(ot);
				if (ot.size() > 3 && ot.compare(ot.size() - 3, 3, "IES") == 0) {
					cands.push_back(ot.substr(0, ot.size() - 3) + "Y");
				}
				if (ot.size() > 2 && ot.compare(ot.size() - 2, 2, "ES") == 0) {
					cands.push_back(ot.substr(0, ot.size() - 2));
				}
				if (ot.size() > 1 && ot.back() == 'S') {
					cands.push_back(ot.substr(0, ot.size() - 1));
				}
				bool matches = false;
				for (const auto &c : cands) {
					if (c == stem) {
						matches = true;
						break;
					}
				}
				if (!matches) {
					continue;
				}
				int idc = find_col(other, up);
				if (idc < 0) {
					idc = find_col(other, "ID");
				}
				if (idc < 0) {
					continue;
				}
				ForeignKey fk;
				fk.child_table = t.name;
				fk.child_column = col;
				fk.parent_table = other.name;
				fk.parent_column = other.columns[(size_t)idc];
				fks.push_back(fk);
				break;
			}
		}
	}
	return fks;
}

struct Pins {
	std::map<std::string, std::string> schema_of;
	std::string explicit_table, explicit_schema;
};

inline Pins PinsFor(const Statement &stmt, const Model *model, const SessionOptions &opt) {
	Pins p;
	if (model && opt.pin_model_schemas) {
		for (const auto &ts : model->table_schemas) {
			p.schema_of[ToUpper(ts.first)] = ts.second;
		}
	}
	if (!stmt.entity_schema.empty()) {
		p.explicit_table = ToUpper(stmt.entity_table);
		p.explicit_schema = stmt.entity_schema;
	}
	return p;
}

// An empty schema marks an ambiguous name: an error only if the statement needs that table.
inline std::vector<TableInfo> ResolveNames(std::vector<TableInfo> schema, const std::vector<std::string> &search_path,
                                           const Pins &pins) {
	std::map<std::string, std::vector<size_t>> by_name;
	for (size_t i = 0; i < schema.size(); i++) {
		by_name[ToUpper(schema[i].name)].push_back(i);
	}
	std::vector<TableInfo> resolved;
	for (auto &kv : by_name) {
		std::vector<size_t> cands = kv.second;
		if (kv.first == pins.explicit_table) {
			std::vector<size_t> in;
			for (size_t idx : cands) {
				if (Same(schema[idx].schema, pins.explicit_schema)) {
					in.push_back(idx);
				}
			}
			if (in.empty()) {
				throw InputError("pql: entity table '" + pins.explicit_schema + "." + schema[cands[0]].name +
				                 "' not found");
			}
			cands.swap(in);
		} else {
			auto pin = pins.schema_of.find(kv.first);
			if (pin != pins.schema_of.end()) {
				std::vector<size_t> in;
				for (size_t idx : cands) {
					if (Same(schema[idx].schema, pin->second)) {
						in.push_back(idx);
					}
				}
				if (!in.empty()) {
					cands.swap(in);
				}
			}
		}
		if (cands.size() == 1) {
			resolved.push_back(schema[cands[0]]);
			continue;
		}
		int pick = -1;
		for (const auto &sp : search_path) {
			int found = -1;
			int count = 0;
			for (size_t idx : cands) {
				if (Same(schema[idx].schema, sp)) {
					if (found < 0) {
						found = (int)idx;
					}
					count++;
				}
			}
			if (count > 1) {
				break;
			}
			if (found >= 0) {
				pick = found;
				break;
			}
		}
		if (pick >= 0) {
			resolved.push_back(schema[(size_t)pick]);
			continue;
		}
		TableInfo amb = schema[cands[0]];
		amb.columns.clear();
		amb.types.clear();
		amb.schema.clear();
		resolved.push_back(amb);
	}
	return resolved;
}

inline Frame EmptyFrame(const TableInfo &t, const std::vector<size_t> &keep) {
	Frame frame;
	frame.name = t.name;
	frame.columns.resize(keep.size());
	for (size_t k = 0; k < keep.size(); k++) {
		frame.columns[k].name = t.columns[keep[k]];
		frame.columns[k].type = t.types[keep[k]];
	}
	return frame;
}

struct PushRule {
	std::string src;
	std::string src_col;
	std::string dst_col;
};

inline const TableInfo *FindLoad(const std::vector<const TableInfo *> &to_load, const std::string &name) {
	for (const TableInfo *t : to_load) {
		if (Same(t->name, name)) {
			return t;
		}
	}
	return nullptr;
}

inline bool PushdownApplies(const Statement &stmt, const Model *model, const SessionOptions &opt,
                            const std::vector<const TableInfo *> &to_load, const std::vector<ForeignKey> &fks) {
	const bool scoring =
	    stmt.kind == StmtKind::PREDICT || stmt.kind == StmtKind::BACKTEST || stmt.kind == StmtKind::EXPLAIN;
	if (!opt.push_entity_filter || !model || !scoring || !stmt.filter) {
		return false;
	}
	if (model->spec_stmt.every.present && !stmt.anchor_is_literal) {
		return false;
	}
	// Past labels are read from the other rows of the entity table.
	if (!model->features.label_hists.empty()) {
		return false;
	}
	const auto *sage = dynamic_cast<const SageLearner *>(model->learner.get());
	if (sage && sage->layers >= 2) {
		for (const auto &fk : fks) {
			if (!FindLoad(to_load, fk.child_table) || !FindLoad(to_load, fk.parent_table) ||
			    Same(fk.parent_table, stmt.entity_table)) {
				continue;
			}
			for (const auto &up : fks) {
				if (Same(up.child_table, fk.parent_table) && Same(up.parent_table, stmt.entity_table)) {
					return false;
				}
			}
		}
	}
	return true;
}

inline std::vector<PushRule> PrimaryRules(const Statement &stmt, const std::string &table,
                                          const std::vector<const TableInfo *> &to_load,
                                          const std::vector<ForeignKey> &fks) {
	const std::string &e = stmt.entity_table;
	std::vector<PushRule> rules;
	for (const auto &fk : fks) {
		if (Same(fk.child_table, table) && Same(fk.parent_table, e)) {
			rules.push_back({e, fk.parent_column, fk.child_column});
		} else if (Same(fk.parent_table, table) && Same(fk.child_table, e)) {
			rules.push_back({e, fk.child_column, fk.parent_column});
		}
	}
	for (const auto &up : fks) {
		if (!Same(up.child_table, e) || Same(up.parent_table, e) || !FindLoad(to_load, up.parent_table)) {
			continue;
		}
		for (const auto &fk : fks) {
			if (Same(fk.parent_table, up.parent_table) && Same(fk.child_table, table) && !Same(table, e)) {
				rules.push_back({up.parent_table, fk.parent_column, fk.child_column});
			}
		}
	}
	return rules;
}

inline bool BuildRowFilter(const TableInfo &dst, const PushRule &rule, const Frame &src,
                           const std::vector<uint8_t> *src_rows, size_t max_keys, host::RowFilter &out) {
	int dc = -1;
	for (size_t c = 0; c < dst.columns.size(); c++) {
		if (Same(dst.columns[c], rule.dst_col)) {
			dc = (int)c;
			break;
		}
	}
	const int sc = src.Find(rule.src_col);
	if (dc < 0 || sc < 0) {
		return false;
	}
	const Column &col = src.columns[(size_t)sc];
	const bool dst_text = dst.types[(size_t)dc] == ColType::CATEGORY;
	if (dst_text != (col.type == ColType::CATEGORY)) {
		return false;
	}
	out.by_keys = true;
	out.column = (size_t)dc;
	out.text = dst_text;
	std::set<double> nums;
	std::set<std::string> texts;
	for (size_t r = 0; r < src.nrows; r++) {
		if ((src_rows && !(*src_rows)[r]) || !col.valid[r]) {
			continue;
		}
		if (dst_text) {
			texts.insert(col.dict.values[col.code[r]]);
		} else {
			nums.insert(col.num[r]);
		}
		if (nums.size() + texts.size() > max_keys) {
			return false;
		}
	}
	out.numbers.assign(nums.begin(), nums.end());
	out.texts.assign(texts.begin(), texts.end());
	return true;
}

inline std::string SqlIdent(const std::string &name) {
	std::string q = "\"";
	for (char c : name) {
		q += c == '"' ? std::string("\"\"") : std::string(1, c);
	}
	return q + "\"";
}

inline std::string SqlNumber(double v) {
	std::ostringstream os;
	if (v == std::floor(v) && std::fabs(v) < 9.0e18) {
		os << (int64_t)v;
	} else {
		os << std::setprecision(17) << v;
	}
	return os.str();
}

inline std::string SqlText(const std::string &v) {
	std::string q = "'";
	for (char c : v) {
		q += c == '\'' ? std::string("''") : std::string(1, c);
	}
	return q + "'";
}

inline std::string FilterSql(const FilterNode *f, const TableInfo &t) {
	if (!f) {
		return std::string();
	}
	if (f->kind == FilterNode::Kind::AND || f->kind == FilterNode::Kind::OR) {
		std::vector<std::string> parts;
		for (const auto &c : f->children) {
			std::string p = FilterSql(c.get(), t);
			if (p.empty() && f->kind == FilterNode::Kind::OR) {
				return std::string();
			}
			if (!p.empty()) {
				parts.push_back("(" + p + ")");
			}
		}
		std::string out;
		for (const auto &p : parts) {
			out += (out.empty() ? "" : f->kind == FilterNode::Kind::AND ? " AND " : " OR ") + p;
		}
		return out;
	}
	if (f->kind != FilterNode::Kind::CMP || f->prediction || f->rhs_is_ref) {
		return std::string();
	}
	int ci = -1;
	for (size_t c = 0; c < t.columns.size(); c++) {
		if (Same(t.columns[c], f->ref.name)) {
			ci = (int)c;
			break;
		}
	}
	if (ci < 0) {
		return std::string();
	}
	const ColType ty = t.types[(size_t)ci];
	const std::string col = SqlIdent(t.columns[(size_t)ci]);
	if (f->op == CmpOp::IS_NULL) {
		return col + " IS NULL";
	}
	if (f->op == CmpOp::IS_NOT_NULL) {
		return col + " IS NOT NULL";
	}
	if (ty == ColType::CATEGORY) {
		if (f->op != CmpOp::EQ && f->op != CmpOp::IN) {
			return std::string();
		}
		std::string list;
		for (const auto &lit : f->values) {
			if (lit.kind != Literal::Kind::STRING) {
				continue;
			}
			list += (list.empty() ? "" : ", ") + SqlText(lit.text);
		}
		return list.empty() ? std::string("FALSE") : "CAST(" + col + " AS VARCHAR) IN (" + list + ")";
	}
	if (ty != ColType::INT64 && ty != ColType::DOUBLE) {
		return std::string();
	}
	const std::string num = "CAST(" + col + " AS DOUBLE PRECISION)";
	if (f->op == CmpOp::IN || f->op == CmpOp::EQ) {
		std::string list;
		for (const auto &lit : f->values) {
			if (lit.kind != Literal::Kind::NUMBER || !std::isfinite(lit.number)) {
				continue;
			}
			list += (list.empty() ? "" : ", ") + SqlNumber(lit.number);
		}
		return list.empty() ? std::string("FALSE") : num + " IN (" + list + ")";
	}
	if (f->values.empty() || f->values[0].kind != Literal::Kind::NUMBER || !std::isfinite(f->values[0].number)) {
		return std::string();
	}
	const char *op = f->op == CmpOp::LT ? " < " : f->op == CmpOp::LE ? " <= " : f->op == CmpOp::GT ? " > "
	                 : f->op == CmpOp::GE                           ? " >= "
	                                                                : nullptr;
	return op ? num + op + SqlNumber(f->values[0].number) : std::string();
}

inline bool EntityKeysComplete(host::Host &h, const TableInfo &et, const Frame &entity,
                               const std::vector<uint8_t> &selected, const std::vector<const TableInfo *> &to_load,
                               const std::vector<ForeignKey> &fks, size_t max_keys) {
	std::set<std::string> key_cols;
	for (const auto &fk : fks) {
		if (Same(fk.parent_table, et.name) && FindLoad(to_load, fk.child_table)) {
			key_cols.insert(ToUpper(fk.parent_column));
		}
	}
	for (const std::string &kc : key_cols) {
		host::RowFilter f;
		if (!BuildRowFilter(et, {et.name, kc, kc}, entity, &selected, max_keys, f)) {
			return false;
		}
		const Column &col = entity.columns[(size_t)entity.Find(kc)];
		const std::set<double> nums(f.numbers.begin(), f.numbers.end());
		const std::set<std::string> texts(f.texts.begin(), f.texts.end());
		size_t have = 0;
		for (size_t r = 0; r < entity.nrows; r++) {
			if (col.valid[r] && (f.text ? texts.count(col.dict.values[col.code[r]]) > 0 : nums.count(col.num[r]) > 0)) {
				have++;
			}
		}
		h.CheckInterrupt();
		if (h.reader().LoadWhere(et, {f.column}, f).nrows != have) {
			return false;
		}
	}
	return true;
}

inline void LoadPushedDown(host::Host &h, const Statement &stmt, const std::vector<const TableInfo *> &to_load,
                           std::map<std::string, std::vector<size_t>> &keep_of, const std::vector<ForeignKey> &fks,
                           const SessionOptions &opt, std::map<std::string, Frame> &frames,
                           std::set<std::string> &filtered) {
	const TableInfo *et = FindLoad(to_load, stmt.entity_table);
	if (!et) {
		return;
	}
	const std::string eup = ToUpper(et->name);
	bool entity_is_child = false;
	for (const auto &fk : fks) {
		if (Same(fk.child_table, et->name) && FindLoad(to_load, fk.parent_table)) {
			entity_is_child = true;
		}
	}
	host::RowFilter entity_filter;
	if (!entity_is_child) {
		entity_filter.sql = FilterSql(stmt.filter.get(), *et);
	}
	h.CheckInterrupt();
	frames[eup] = entity_filter.sql.empty() ? h.reader().Load(*et, keep_of[eup])
	                                        : h.reader().LoadWhere(*et, keep_of[eup], entity_filter);
	if (!entity_filter.sql.empty()) {
		filtered.insert(eup);
	}
	const Frame &entity = frames[eup];
	std::vector<uint8_t> selected(entity.nrows, 0);
	size_t nsel = 0;
	for (size_t r = 0; r < entity.nrows; r++) {
		if (EvalFilter(stmt.filter.get(), entity, r)) {
			selected[r] = 1;
			nsel++;
		}
	}
	if (entity_filter.sql.empty() && nsel * 10 > entity.nrows) {
		return;
	}
	if (!entity_filter.sql.empty() && !EntityKeysComplete(h, *et, entity, selected, to_load, fks, opt.pushdown_max_keys)) {
		frames.erase(eup);
		filtered.erase(eup);
		return;
	}
	std::map<std::string, PushRule> rule_of;
	for (const TableInfo *t : to_load) {
		if (t == et) {
			continue;
		}
		std::vector<PushRule> rules = PrimaryRules(stmt, t->name, to_load, fks);
		if (rules.size() == 1) {
			rule_of[ToUpper(t->name)] = rules[0];
		}
	}
	bool progress = true;
	while (progress) {
		progress = false;
		for (const TableInfo *t : to_load) {
			const std::string up = ToUpper(t->name);
			auto rit = rule_of.find(up);
			if (frames.count(up) || rit == rule_of.end()) {
				continue;
			}
			auto sit = frames.find(ToUpper(rit->second.src));
			if (sit == frames.end()) {
				continue;
			}
			const std::vector<uint8_t> *rows = Same(rit->second.src, et->name) ? &selected : nullptr;
			host::RowFilter filter;
			const bool ok = BuildRowFilter(*t, rit->second, sit->second, rows, opt.pushdown_max_keys, filter);
			rule_of.erase(rit);
			if (!ok) {
				continue;
			}
			h.CheckInterrupt();
			frames[up] = h.reader().LoadWhere(*t, keep_of[up], filter);
			filtered.insert(up);
			progress = true;
		}
	}
}

inline bool ClockedThroughFiltered(const Database &db, const std::set<std::string> &filtered) {
	for (const Link &lk : db.links) {
		if (!lk.clock_table.empty() &&
		    (filtered.count(ToUpper(lk.child_table)) || filtered.count(ToUpper(lk.clock_table)))) {
			return true;
		}
	}
	return false;
}

inline bool FillFullTimeMax(host::Host &h, Database &db, const std::vector<const TableInfo *> &to_load,
                            const std::set<std::string> &filtered, const std::string &target_table) {
	for (const Link &lk : db.links) {
		const std::string up = ToUpper(lk.child_table);
		if (!Same(lk.child_table, target_table) || !filtered.count(up) || !lk.dated || db.full_time_max.count(up)) {
			continue;
		}
		if (!lk.time_source.empty() || lk.child_time_col < 0) {
			return false;
		}
		const TableInfo *t = FindLoad(to_load, lk.child_table);
		const std::string col_name = db.At(lk.child_table).columns[(size_t)lk.child_time_col].name;
		int ci = -1;
		for (size_t c = 0; t && c < t->columns.size(); c++) {
			if (Same(t->columns[c], col_name)) {
				ci = (int)c;
			}
		}
		if (ci < 0) {
			return false;
		}
		host::RowFilter latest;
		const std::string col = SqlIdent(t->columns[(size_t)ci]);
		latest.sql = col + " >= (SELECT max(" + col + ") FROM " + SqlIdent(t->schema) + "." + SqlIdent(t->name) + ")";
		h.CheckInterrupt();
		const Frame f = h.reader().LoadWhere(*t, {(size_t)ci}, latest);
		double m = -std::numeric_limits<double>::infinity();
		for (size_t r = 0; r < f.nrows; r++) {
			if (f.columns[0].valid[r] && std::isfinite(f.columns[0].num[r]) && f.columns[0].num[r] > m) {
				m = f.columns[0].num[r];
			}
		}
		if (!std::isfinite(m)) {
			return false;
		}
		db.full_time_max[up] = m;
	}
	return true;
}

using FrameSource = std::function<bool(const TableInfo &, const std::vector<size_t> &, Frame &)>;

inline Database LoadDatabase(host::Host &h, const Statement &stmt, const Model *model, const SessionOptions &opt,
                             bool schema_only, std::vector<std::pair<std::string, std::string>> *loaded = nullptr,
                             const FrameSource *source = nullptr) {
	std::vector<TableInfo> schema =
	    ResolveNames(h.catalog().Tables(), h.catalog().SearchPath(), PinsFor(stmt, model, opt));
	const std::vector<ForeignKey> all_fks = ForeignKeysFromSchema(h.catalog().ForeignKeys(), schema);

	std::set<std::string> want;
	want.insert(ToUpper(stmt.entity_table));
	const std::string resource_up = stmt.kind == StmtKind::OPTIMIZE && stmt.optimize.Assigning()
	                                    ? ToUpper(stmt.optimize.assign.resources.qualifier)
	                                    : std::string();
	if (!resource_up.empty()) {
		want.insert(resource_up);
	}
	if (!stmt.target.target_table.empty() && stmt.target.target_table != "*") {
		want.insert(ToUpper(stmt.target.target_table));
	}
	for (const auto &fk : all_fks) {
		if (Same(fk.parent_table, stmt.entity_table)) {
			want.insert(ToUpper(fk.child_table));
		}
	}
	for (const auto &fk : all_fks) {
		if (!Same(fk.child_table, stmt.entity_table) || Same(fk.parent_table, stmt.entity_table)) {
			continue;
		}
		want.insert(ToUpper(fk.parent_table));
		for (const auto &fk2 : all_fks) {
			if (Same(fk2.parent_table, fk.parent_table) && !Same(fk2.child_table, stmt.entity_table)) {
				want.insert(ToUpper(fk2.child_table));
			}
		}
	}
	const bool hops = (model ? model->spec_stmt : stmt).options.Num("HOPS", 0) > 0.5;
	if (hops) {
		std::set<std::string> owners {ToUpper(stmt.entity_table)};
		for (const auto &fk : all_fks) {
			if (Same(fk.child_table, stmt.entity_table) && !Same(fk.parent_table, stmt.entity_table)) {
				owners.insert(ToUpper(fk.parent_table));
			}
		}
		std::set<std::string> more;
		for (const auto &fk : all_fks) {
			if (!owners.count(ToUpper(fk.parent_table)) || Same(fk.child_table, stmt.entity_table)) {
				continue;
			}
			for (const auto &fk2 : all_fks) {
				if (!Same(fk2.child_table, fk.child_table) || owners.count(ToUpper(fk2.parent_table)) ||
				    Same(fk2.parent_table, stmt.entity_table)) {
					continue;
				}
				more.insert(ToUpper(fk2.parent_table));
				for (const auto &fk3 : all_fks) {
					if (Same(fk3.parent_table, fk2.parent_table) && !Same(fk3.child_table, stmt.entity_table)) {
						more.insert(ToUpper(fk3.child_table));
					}
				}
			}
		}
		want.insert(more.begin(), more.end());
	}
	auto has_time = [&](const TableInfo &t) {
		for (size_t i = 0; i < t.types.size(); i++) {
			if (t.types[i] == ColType::TIMESTAMP) {
				return true;
			}
		}
		for (const auto &c : t.columns) {
			const std::string up = ToUpper(c);
			if (up.find("DATE") != std::string::npos || up.find("TIME") != std::string::npos) {
				return true;
			}
		}
		return false;
	};
	{
		std::set<std::string> clock_tables;
		for (const auto &w : want) {
			const TableInfo *ct = FindSchema(schema, w);
			if (!ct || has_time(*ct)) {
				continue;
			}
			for (const auto &fk : all_fks) {
				if (ToUpper(fk.child_table) != w) {
					continue;
				}
				const TableInfo *pt = FindSchema(schema, fk.parent_table);
				if (pt && has_time(*pt)) {
					clock_tables.insert(ToUpper(fk.parent_table));
				}
			}
		}
		want.insert(clock_tables.begin(), clock_tables.end());
	}
	if (!stmt.graph_tables.empty()) {
		std::set<std::string> allow;
		allow.insert(ToUpper(stmt.entity_table));
		if (!stmt.target.target_table.empty() && stmt.target.target_table != "*") {
			allow.insert(ToUpper(stmt.target.target_table));
		}
		for (const auto &g : stmt.graph_tables) {
			allow.insert(ToUpper(g));
		}
		std::set<std::string> pruned;
		for (const auto &w : want) {
			if (allow.count(w)) {
				pruned.insert(w);
			}
		}
		want.swap(pruned);
	}

	std::set<std::string> filter_cols;
	CollectFilterColumns(stmt.filter.get(), filter_cols);
	CollectFilterColumns(stmt.target.filter.get(), filter_cols);
	if (!stmt.anchor.name.empty()) {
		filter_cols.insert(ToUpper(stmt.anchor.name));
	}
	if (!stmt.target.ref.name.empty()) {
		filter_cols.insert(ToUpper(stmt.target.ref.name));
	}

	const std::string entity_up = ToUpper(stmt.entity_table);
	const bool text = model ? !model->features.text_cols.empty() : stmt.options.Num("TEXT", 1) > 0.5;
	std::set<std::string> text_parents;
	for (const auto &fk : all_fks) {
		if (text && Same(fk.child_table, stmt.entity_table) && !Same(fk.parent_table, stmt.entity_table)) {
			text_parents.insert(ToUpper(fk.parent_table));
		}
	}

	std::vector<const TableInfo *> to_load;
	std::map<std::string, std::vector<size_t>> keep_of;
	for (const auto &t : schema) {
		if (t.schema.empty() || !want.count(ToUpper(t.name))) {
			continue;
		}
		const bool is_entity = ToUpper(t.name) == entity_up || ToUpper(t.name) == resource_up;
		std::vector<size_t> keep;
		for (size_t c = 0; c < t.columns.size(); c++) {
			const ColType ty = t.types[c];
			if (ty == ColType::INVALID) {
				continue;
			}
			const std::string up = ToUpper(t.columns[c]);
			bool needed = ty != ColType::CATEGORY || is_entity || text_parents.count(ToUpper(t.name));
			if (!needed && filter_cols.count(up)) {
				needed = true;
			}
			if (!needed) {
				for (const auto &fk : all_fks) {
					if ((Same(fk.child_table, t.name) && ToUpper(fk.child_column) == up) ||
					    (Same(fk.parent_table, t.name) && ToUpper(fk.parent_column) == up)) {
						needed = true;
						break;
					}
				}
			}
			if (needed) {
				keep.push_back(c);
			}
		}
		to_load.push_back(&t);
		keep_of[ToUpper(t.name)] = std::move(keep);
	}

	std::map<std::string, Frame> frames;
	std::set<std::string> filtered;
	if (!schema_only && !hops && PushdownApplies(stmt, model, opt, to_load, all_fks)) {
		LoadPushedDown(h, stmt, to_load, keep_of, all_fks, opt, frames, filtered);
	}
	Database db;
	for (const TableInfo *t : to_load) {
		const std::string up = ToUpper(t->name);
		auto it = frames.find(up);
		Frame given;
		if (it != frames.end()) {
			db.tables.push_back(std::move(it->second));
		} else if (!schema_only && source && (*source)(*t, keep_of[up], given)) {
			db.tables.push_back(std::move(given));
		} else {
			h.CheckInterrupt();
			db.tables.push_back(schema_only ? EmptyFrame(*t, keep_of[up]) : h.reader().Load(*t, keep_of[up]));
		}
		if (t->primary_key.size() == 1) {
			db.tables.back().primary_key = t->primary_key[0];
		}
		if (loaded) {
			loaded->emplace_back(t->name, t->schema);
		}
	}
	for (const auto &t : schema) {
		if (!t.schema.empty() || !want.count(ToUpper(t.name))) {
			continue;
		}
		throw InputError("pql: '" + t.name +
		                 "' exists in more than one schema and none of them is the current one. "
		                 "SET schema to the one you mean, or rename so the name is unique");
	}
	if (db.Find(stmt.entity_table) < 0) {
		throw InputError("pql: entity table '" + stmt.entity_table + "' not found");
	}
	for (const auto &fk : all_fks) {
		if (db.Find(fk.child_table) >= 0 && db.Find(fk.parent_table) >= 0) {
			db.fks.push_back(fk);
		}
	}
	db.BuildLinks(stmt.graph_tables);
	if (hops) {
		AddHopFrames(db, stmt.entity_table, stmt.graph_tables);
	}
	if (!filtered.empty() && (ClockedThroughFiltered(db, filtered) ||
	                          (stmt.kind != StmtKind::PREDICT &&
	                           !FillFullTimeMax(h, db, to_load, filtered, model->spec_stmt.target.target_table)))) {
		SessionOptions full = opt;
		full.push_entity_filter = false;
		if (loaded) {
			loaded->clear();
		}
		return LoadDatabase(h, stmt, model, full, schema_only, loaded, source);
	}
	return db;
}

inline OutType KeyOutType(const Column &kc) {
	switch (kc.type) {
	case ColType::CATEGORY:
		return OutType::VARCHAR;
	case ColType::DOUBLE:
		return OutType::DOUBLE;
	case ColType::TIMESTAMP:
		return OutType::TIMESTAMP;
	default:
		return OutType::BIGINT;
	}
}

inline OutValue KeyValue(const Column &kc, size_t row) {
	if (row >= kc.valid.size() || !kc.valid[row]) {
		return OutValue::Null(KeyOutType(kc));
	}
	switch (kc.type) {
	case ColType::CATEGORY: {
		const uint32_t code = kc.code[row];
		return OutValue::Text(code < kc.dict.values.size() ? kc.dict.values[code] : std::string());
	}
	case ColType::DOUBLE:
		return OutValue::Double(kc.num[row]);
	case ColType::TIMESTAMP:
		return OutValue::Timestamp((int64_t)kc.num[row]);
	default:
		return OutValue::BigInt((int64_t)kc.num[row]);
	}
}

inline int EntityKeyColumn(const Database &db, const Frame &entity) {
	int key_col = entity.primary_key.empty() ? -1 : entity.Find(entity.primary_key);
	if (key_col < 0) {
		key_col = entity.Find("id");
	}
	if (key_col < 0) {
		std::string sing = entity.name;
		if (sing.size() > 1 && (sing.back() == 's' || sing.back() == 'S')) {
			sing.pop_back();
		}
		key_col = entity.Find(sing + "_id");
	}
	if (key_col < 0) {
		for (const auto &fk : db.fks) {
			if (ToUpper(fk.parent_table) == ToUpper(entity.name)) {
				key_col = entity.Find(fk.parent_column);
				break;
			}
		}
	}
	return key_col;
}

inline OutValue Metric(double v) {
	return std::isnan(v) ? OutValue::Null(OutType::DOUBLE) : OutValue::Double(v);
}

class ChunkedTrain {
public:
	ChunkedTrain(host::Host &h, const Statement &stmt, const SessionOptions &opt) : h_(h), stmt_(stmt), opt_(opt) {
		chunks_.prepare = [this](double cutoff) { Prepare(cutoff); };
		chunks_.moments = [this](const std::string &table, const std::string &column, ColumnMoments &out) {
			auto it = moments_.find({ToUpper(table), ToUpper(column)});
			if (it == moments_.end()) {
				return false;
			}
			out = it->second;
			return true;
		};
		chunks_.ties = [this](const std::string &table, double &share) {
			auto it = ties_.find(ToUpper(table));
			if (it == ties_.end()) {
				return false;
			}
			share = it->second;
			return true;
		};
		chunks_.collect = [this](const FeatureSpec &spec, int anchor_col, const MatrixSpill &spill) {
			return Collect(spec, anchor_col, spill);
		};
	}

	bool Plan() {
		if (opt_.train_chunk_rows == 0 || stmt_.kind != StmtKind::TRAIN || stmt_.every.present ||
		    stmt_.options.Num("HOPS", 0) > 0.5 ||
		    !stmt_.graph_tables.empty() || ToUpper(stmt_.options.Str("ARCH", "mlp")) == "SAGE") {
			return false;
		}
		const std::vector<TableInfo> schema =
		    ResolveNames(h_.catalog().Tables(), h_.catalog().SearchPath(), PinsFor(stmt_, nullptr, opt_));
		const std::vector<ForeignKey> fks = ForeignKeysFromSchema(h_.catalog().ForeignKeys(), schema);
		std::map<std::string, int> refs;
		for (const auto &fk : fks) {
			if (Same(fk.child_table, stmt_.entity_table) && !Same(fk.parent_table, stmt_.entity_table)) {
				return false;
			}
			if (Same(fk.parent_table, stmt_.entity_table) && !Same(fk.child_table, stmt_.entity_table)) {
				refs[ToUpper(fk.child_table)]++;
				keys_[ToUpper(fk.child_table)] = {fk.parent_column, fk.child_column};
			}
		}
		for (const auto &kv : refs) {
			if (kv.second != 1) {
				return false;
			}
			for (const auto &fk : fks) {
				if (ToUpper(fk.parent_table) == kv.first) {
					return false;
				}
			}
			bool timed = false;
			for (const auto &t : schema) {
				if (ToUpper(t.name) == kv.first && !t.schema.empty()) {
					for (ColType ty : t.types) {
						timed = timed || ty == ColType::TIMESTAMP;
					}
					if (h_.catalog().KeyedReadCost(t, keys_[kv.first].second) == host::KeyedRead::UNSUPPORTED) {
						return false;
					}
				}
			}
			if (!timed) {
				return false;
			}
		}
		return !refs.empty();
	}

	bool LoadBase(std::vector<std::pair<std::string, std::string>> *loaded) {
		FrameSource empty = [this](const TableInfo &t, const std::vector<size_t> &keep, Frame &out) {
			const std::string up = ToUpper(t.name);
			if (!keys_.count(up)) {
				return false;
			}
			infos_[up] = t;
			keeps_[up] = keep;
			out = EmptyFrame(t, keep);
			return true;
		};
		base_ = LoadDatabase(h_, stmt_, nullptr, opt_, false, loaded, &empty);
		if (base_.tables.size() != infos_.size() + 1 || base_.Find(stmt_.entity_table) < 0) {
			return false;
		}
		for (const auto &kv : infos_) {
			const Frame &f = base_.At(kv.first);
			if (Database::GuessTimeColumn(f) < 0) {
				return false;
			}
		}
		return true;
	}

	const Database &Base() const {
		return base_;
	}
	const TrainChunks &Chunks() const {
		return chunks_;
	}

private:
	void Prepare(double cutoff) {
		const bool bounded = std::isfinite(cutoff);
		moments_.clear();
		for (const auto &kv : infos_) {
			const std::string &up = kv.first;
			uint64_t row = 0;
			double tmax = -std::numeric_limits<double>::infinity();
			InstantCounter instants;
			h_.reader().Scan(kv.second, keeps_[up], [&](Frame &f) {
				h_.CheckInterrupt();
				for (auto &c : f.columns) {
					if (!c.IsNumeric()) {
						continue;
					}
					for (size_t r = 0; r < f.nrows; r++) {
						if (c.valid[r] && !std::isfinite(c.num[r])) {
							c.valid[r] = 0;
							c.num[r] = 0.0;
						}
					}
				}
				const int tc = Database::GuessTimeColumn(f);
				std::vector<double> ctime(f.nrows, std::numeric_limits<double>::quiet_NaN());
				if (tc >= 0) {
					const Column &own = f.columns[(size_t)tc];
					for (size_t r = 0; r < f.nrows; r++) {
						if (own.valid[r]) {
							ctime[r] = own.num[r];
							if (std::isfinite(ctime[r]) && ctime[r] > tmax) {
								tmax = ctime[r];
							}
						}
					}
				}
				const int kc = f.Find(keys_[up].second);
				if (kc >= 0) {
					const Column &key = f.columns[(size_t)kc];
					for (size_t r = 0; r < f.nrows; r++) {
						if (key.valid[r] && std::isfinite(ctime[r]) && (!bounded || ctime[r] <= cutoff)) {
							instants.Add(InstantCounter::KeyHash(key, r), ctime[r]);
						}
					}
				}
				for (const auto &c : f.columns) {
					if (!c.IsNumeric()) {
						continue;
					}
					ColumnMoments &m = moments_[{up, ToUpper(c.name)}];
					for (size_t r = 0; r < f.nrows; r++) {
						m.Add(row + r, c.num[r], c.valid[r] & (uint8_t)(!bounded || ctime[r] <= cutoff));
					}
				}
				row += f.nrows;
			});
			rows_[up] = row;
			tmax_[up] = tmax;
			ties_[up] = instants.TieShare();
		}
	}

	Dataset Collect(const FeatureSpec &spec, int anchor_col, const MatrixSpill &spill) {
		const std::string eup = ToUpper(stmt_.entity_table);
		Frame &entity = base_.tables[(size_t)base_.Find(stmt_.entity_table)];
		const size_t n = entity.nrows;
		bool cheap = true;
		for (const auto &kv : infos_) {
			cheap = cheap && h_.catalog().KeyedReadCost(kv.second, keys_[kv.first].second) == host::KeyedRead::INDEXED;
		}
		const size_t slice_rows = std::max<size_t>(1, cheap ? opt_.train_chunk_rows : opt_.train_unindexed_chunk_rows);
		const size_t max_keys = cheap ? opt_.pushdown_max_keys : std::max<size_t>(1, n);
		uint64_t most = 0;
		for (const auto &kv : rows_) {
			most = std::max(most, kv.second);
		}
		size_t parts = (size_t)((most + slice_rows - 1) / slice_rows);
		if (parts > 1) {
			parts = std::max(parts, (n + max_keys - 1) / std::max<size_t>(1, max_keys));
		}
		parts = std::max<size_t>(1, std::min(parts, std::max<size_t>(1, n)));
		Dataset out;
		out.x = FloatBuffer(spill);
		out.width = spec.width;
		if (parts > 1) {
			ReserveExamples(out, n, spill);
		}
		for (size_t k = 0; k < parts; k++) {
			std::vector<uint8_t> mask(n, 0);
			std::fill(mask.begin() + (ptrdiff_t)(n * k / parts), mask.begin() + (ptrdiff_t)(n * (k + 1) / parts), 1);
			std::map<std::string, host::RowFilter> filters;
			for (const auto &kv : infos_) {
				host::RowFilter f;
				const auto &key = keys_[kv.first];
				if (parts > 1 &&
				    BuildRowFilter(kv.second, {stmt_.entity_table, key.first, key.second}, entity, &mask, max_keys, f)) {
					filters[kv.first] = f;
				}
			}
			Frame held = std::move(entity);
			FrameSource src = [&](const TableInfo &t, const std::vector<size_t> &keep, Frame &f) {
				const std::string up = ToUpper(t.name);
				if (up == eup) {
					f = std::move(held);
					return true;
				}
				if (!infos_.count(up)) {
					return false;
				}
				h_.CheckInterrupt();
				auto it = filters.find(up);
				f = it == filters.end() ? h_.reader().Load(t, keep) : h_.reader().LoadWhere(t, keep, it->second);
				return true;
			};
			Database part = LoadDatabase(h_, stmt_, nullptr, opt_, false, nullptr, &src);
			const int pe = part.Find(stmt_.entity_table);
			if (pe < 0) {
				entity = std::move(held);
				throw std::runtime_error("pql: the entity table vanished between two reads");
			}
			struct Restore {
				Frame &to, &from;
				~Restore() {
					to = std::move(from);
				}
			} restore {entity, part.tables[(size_t)pe]};
			bool same = part.links.size() == base_.links.size();
			for (size_t l = 0; same && l < part.links.size(); l++) {
				same = Same(part.links[l].child_table, base_.links[l].child_table) &&
				       Same(part.links[l].parent_table, base_.links[l].parent_table) &&
				       part.links[l].dated == base_.links[l].dated;
			}
			if (!same) {
				throw std::runtime_error("pql: the tables changed while training read them; run TRAIN again");
			}
			for (const auto &kv : tmax_) {
				part.full_time_max[kv.first] = kv.second;
			}
			const AggCache cache = BuildAggCache(part, spec);
			Dataset piece = CollectExamples(part, stmt_, spec, cache, anchor_col, true, &mask, spill);
			out.examples.insert(out.examples.end(), piece.examples.begin(), piece.examples.end());
			out.x.Append(piece.x.Data(), piece.x.Size());
			out.censored += piece.censored;
			out.no_anchor += piece.no_anchor;
		}
		return out;
	}

	host::Host &h_;
	const Statement &stmt_;
	SessionOptions opt_;
	TrainChunks chunks_;
	Database base_;
	std::map<std::string, std::pair<std::string, std::string>> keys_;
	std::map<std::string, TableInfo> infos_;
	std::map<std::string, std::vector<size_t>> keeps_;
	std::map<std::pair<std::string, std::string>, ColumnMoments> moments_;
	std::map<std::string, uint64_t> rows_;
	std::map<std::string, double> tmax_;
	std::map<std::string, double> ties_;
};

class Runner {
public:
	Runner(host::Host &h, const SessionOptions &opt) : h_(h), opt_(opt) {
	}

	std::vector<OutColumn> Describe(const std::string &query) {
		Statement stmt = Prepare(query);
		Dispatch(stmt, nullptr);
		return columns_;
	}

	void Execute(const std::string &query, host::ResultSink &sink) {
		const StatementHooks hooks {[this]() { h_.CheckInterrupt(); },
		                            [this](size_t bytes, const char *what, bool on_disk) {
			                            h_.WillAllocate(bytes, what, on_disk);
		                            }};
		const ScopedHooks scoped(hooks);
		Statement stmt = Prepare(query);
		Dispatch(stmt, &sink);
		if (!began_) {
			sink.Begin(columns_);
		}
		sink.End();
	}

private:
	host::Host &h_;
	SessionOptions opt_;
	host::ResultSink *sink_ = nullptr;
	std::vector<OutColumn> columns_;
	bool began_ = false;

	CancelCheck Cancel() {
		return [this]() { h_.CheckInterrupt(); };
	}

	bool Describing() const {
		return sink_ == nullptr;
	}

	void Begin(std::vector<OutColumn> cols) {
		columns_ = std::move(cols);
		if (sink_) {
			sink_->Begin(columns_);
			began_ = true;
		}
	}
	void Emit(const std::vector<OutValue> &row) {
		sink_->Row(row);
	}

	Statement Prepare(const std::string &query) {
		Statement stmt = Parse(query);
		if (stmt.split.present) {
			ResolveTemporalLiteral(h_, stmt.split.validate_from, "SPLIT VALIDATE FROM");
			ResolveTemporalLiteral(h_, stmt.split.test_from, "SPLIT TEST FROM");
		}
		if (stmt.anchor_is_literal) {
			ResolveTemporalLiteral(h_, stmt.anchor_literal, "AT");
		}
		if (stmt.has_from) {
			ResolveTemporalLiteral(h_, stmt.backtest_from, "BACKTEST FROM");
		}
		if (stmt.has_to) {
			ResolveTemporalLiteral(h_, stmt.backtest_to, "BACKTEST TO");
		}
		if (stmt.kind == StmtKind::TRAIN || stmt.kind == StmtKind::PREDICT || stmt.kind == StmtKind::OPTIMIZE) {
			const std::vector<TableInfo> sch = h_.catalog().Tables();
			const TableInfo *entity_schema = FindSchema(sch, stmt.entity_table, stmt.entity_schema);
			ResolveFilterTimestamps(h_, stmt.filter.get(), entity_schema);
			if (!stmt.target.target_table.empty() && stmt.target.target_table != "*") {
				ResolveFilterTimestamps(h_, stmt.target.filter.get(), FindSchema(sch, stmt.target.target_table));
			}
			ResolveAggregateTimestamps(h_, stmt.optimize.objective, entity_schema);
			for (auto &c : stmt.optimize.constraints) {
				ResolveAggregateTimestamps(h_, c.total, entity_schema);
			}
		}
		return stmt;
	}

	void Dispatch(Statement &stmt, host::ResultSink *sink) {
		sink_ = sink;
		switch (stmt.kind) {
		case StmtKind::TRAIN:
			RunTrain(stmt);
			break;
		case StmtKind::PREDICT:
			RunPredict(stmt);
			break;
		case StmtKind::BACKTEST:
			RunBacktest(stmt);
			break;
		case StmtKind::EXPLAIN:
			RunExplainModel(stmt);
			break;
		case StmtKind::SHOW_MODELS:
			RunShowModels();
			break;
		case StmtKind::OPTIMIZE:
			RunOptimizeStmt(stmt);
			break;
		case StmtKind::DROP_MODEL:
			RunDrop(stmt);
			break;
		}
	}

	std::shared_ptr<const Model> RequireModel(const std::string &name) {
		auto model = h_.models().Get(name);
		if (!model) {
			throw InputError("pql: no model named '" + name + "'; TRAIN it first");
		}
		return model;
	}

	void RunTrain(Statement &stmt) {
		const std::vector<OutColumn> cols = {
		    {"model", OutType::VARCHAR},     {"target", OutType::VARCHAR},   {"train_rows", OutType::BIGINT},
		    {"val_rows", OutType::BIGINT},   {"test_rows", OutType::BIGINT}, {"positives", OutType::BIGINT},
		    {"metric", OutType::VARCHAR},    {"val", OutType::DOUBLE},       {"test", OutType::DOUBLE},
		    {"pr_auc", OutType::DOUBLE},     {"baseline", OutType::DOUBLE},  {"censored", OutType::BIGINT},
		    {"no_anchor", OutType::BIGINT},  {"features", OutType::BIGINT},  {"epochs", OutType::BIGINT}};
		if (Describing()) {
			columns_ = cols;
			return;
		}
		if (h_.models().ExistsForTrain(stmt.model) && !stmt.or_replace) {
			throw InputError("pql: a model named '" + stmt.model +
			                 "' already exists. Use TRAIN OR REPLACE MODEL to replace it, or DROP MODEL " +
			                 stmt.model + " first");
		}
		std::vector<std::pair<std::string, std::string>> loaded;
		Model model;
		model.name = stmt.model;
		TrainReport rep;
		ChunkedTrain chunked(h_, stmt, opt_);
		if (chunked.Plan() && chunked.LoadBase(&loaded)) {
			rep = TrainModel(chunked.Base(), stmt, model, Cancel(), &chunked.Chunks(), opt_.spill);
		} else {
			loaded.clear();
			Database db = LoadDatabase(h_, stmt, nullptr, opt_, false, &loaded);
			rep = TrainModel(db, stmt, model, Cancel(), nullptr, opt_.spill);
		}
		model.table_schemas = loaded;
		h_.models().Put(std::move(model), rep);
		Begin(cols);
		Emit({OutValue::Text(stmt.model), OutValue::Text(stmt.target.ToString()),
		      OutValue::BigInt((int64_t)rep.n_train), OutValue::BigInt((int64_t)rep.n_val),
		      OutValue::BigInt((int64_t)rep.n_test), OutValue::BigInt((int64_t)rep.n_positives),
		      OutValue::Text(rep.metric_name), Metric(rep.val_metric), Metric(rep.test_metric), Metric(rep.pr_auc),
		      rep.baseline_metric > 0 ? OutValue::Double(rep.baseline_metric) : OutValue::Null(OutType::DOUBLE),
		      OutValue::BigInt((int64_t)rep.n_censored), OutValue::BigInt((int64_t)rep.n_no_anchor),
		      OutValue::BigInt(rep.width), OutValue::BigInt(rep.epochs_run)});
	}

	Statement WithModelEntity(const Statement &stmt, const Model &model) {
		Statement effective = stmt;
		if (effective.entity_table.empty()) {
			effective.entity_table = model.spec_stmt.entity_table;
			effective.entity_schema = model.spec_stmt.entity_schema;
		}
		return effective;
	}

	void RunPredict(Statement &stmt) {
		auto model = RequireModel(stmt.model);
		Statement effective = WithModelEntity(stmt, *model);
		Database db = LoadDatabase(h_, effective, model.get(), opt_, Describing());
		std::vector<Prediction> preds;
		if (!Describing()) {
			preds = pql::RunPredict(db, *model, effective, Cancel());
		}
		const Frame &entity = db.At(effective.entity_table);
		const int key_col = EntityKeyColumn(db, entity);
		const OutType key_type = key_col >= 0 ? KeyOutType(entity.columns[(size_t)key_col]) : OutType::BIGINT;
		const bool generated_anchor = model->spec_stmt.every.present;
		const int anchor_out =
		    (effective.anchor_is_literal || generated_anchor) ? -1 : ResolveAnchorColumn(entity, effective);
		const bool literal_anchor =
		    (effective.anchor_is_literal || generated_anchor) && (!preds.empty() || opt_.stable_shape || Describing());
		const bool with_anchor = anchor_out >= 0 || literal_anchor;
		std::vector<OutColumn> cols;
		cols.push_back({key_col >= 0 ? entity.columns[(size_t)key_col].name : std::string("entity"), key_type});
		if (with_anchor) {
			cols.push_back(
			    {anchor_out >= 0 ? entity.columns[(size_t)anchor_out].name : std::string("anchor"), OutType::TIMESTAMP});
		}
		cols.push_back({"prediction", OutType::DOUBLE});
		Begin(cols);
		if (Describing()) {
			return;
		}
		for (const auto &p : preds) {
			OutValue key = key_col < 0 ? OutValue::BigInt((int64_t)p.entity_row)
			                           : KeyValue(entity.columns[(size_t)key_col], p.entity_row);
			if (with_anchor) {
				Emit({key, OutValue::Timestamp((int64_t)p.anchor), OutValue::Double(p.value)});
			} else {
				Emit({key, OutValue::Double(p.value)});
			}
		}
	}

	void RunExplainModel(Statement &stmt) {
		const std::vector<OutColumn> cols = {
		    {"feature", OutType::VARCHAR}, {"slots", OutType::BIGINT}, {"importance", OutType::DOUBLE}};
		auto model = RequireModel(stmt.model);
		if (Describing()) {
			columns_ = cols;
			return;
		}
		Statement effective = WithModelEntity(stmt, *model);
		Database db = LoadDatabase(h_, effective, model.get(), opt_, false);
		auto imp = pql::RunExplain(db, *model, effective, Cancel());
		Begin(cols);
		for (const auto &f : imp) {
			Emit({OutValue::Text(f.feature), OutValue::BigInt((int64_t)f.slots), Metric(f.drop)});
		}
	}

	void RunBacktest(Statement &stmt) {
		auto model = RequireModel(stmt.model);
		Statement effective = WithModelEntity(stmt, *model);
		Database db = LoadDatabase(h_, effective, model.get(), opt_, Describing());
		std::vector<BacktestRow> rows;
		if (!Describing()) {
			rows = pql::RunBacktest(db, *model, effective, Cancel());
		}
		const Frame &entity = db.At(effective.entity_table);
		const int key_col = EntityKeyColumn(db, entity);
		const OutType key_type = key_col >= 0 ? KeyOutType(entity.columns[(size_t)key_col]) : OutType::BIGINT;
		Begin({{key_col >= 0 ? entity.columns[(size_t)key_col].name : std::string("entity"), key_type},
		       {"anchor", OutType::TIMESTAMP},
		       {"predicted", OutType::DOUBLE},
		       {"actual", OutType::DOUBLE},
		       {"error", OutType::DOUBLE},
		       {"baseline", OutType::DOUBLE}});
		if (Describing()) {
			return;
		}
		for (const auto &r : rows) {
			OutValue key = key_col < 0 ? OutValue::BigInt((int64_t)r.entity_row)
			                           : KeyValue(entity.columns[(size_t)key_col], r.entity_row);
			Emit({key, OutValue::Timestamp((int64_t)r.anchor), OutValue::Double(r.predicted),
			      OutValue::Double(r.actual), OutValue::Double(r.predicted - r.actual), OutValue::Double(r.baseline)});
		}
	}

	struct OptimizeShape {
		bool choosing = false;
		bool assigning = false;
		int lever_col = -1;
		bool begin_is_timestamp = false;
		bool has_plan = false;
	};

	OptimizeShape DescribeOptimize(const Database &db, const Frame &entity, const Statement &stmt) {
		OptimizeShape s;
		const OptimizeSpec &spec = stmt.optimize;
		s.assigning = spec.Assigning();
		s.choosing = s.assigning || spec.Choosing();
		if (s.choosing) {
			s.lever_col = entity.Find(s.assigning ? spec.assign.lever.name : spec.lever.name);
		}
		if (s.assigning && spec.assign.sequenced) {
			const AssignSpec &a = spec.assign;
			if (a.has_window) {
				const int wf = entity.Find(a.window_from.name);
				s.begin_is_timestamp = wf >= 0 && entity.columns[(size_t)wf].type == ColType::TIMESTAMP;
			}
			if (!a.free_from.name.empty()) {
				const int rt = db.Find(a.resources.qualifier);
				if (rt >= 0) {
					const Frame &res = db.tables[(size_t)rt];
					const int ff = res.Find(a.free_from.name);
					if (ff >= 0) {
						s.begin_is_timestamp = res.columns[(size_t)ff].type == ColType::TIMESTAMP;
					}
				}
			}
		}
		return s;
	}

	void RunOptimizeStmt(Statement &stmt) {
		std::shared_ptr<const Model> model;
		if (!stmt.model.empty()) {
			model = RequireModel(stmt.model);
		}
		const OptimizeSpec &spec = stmt.optimize;
		if (spec.explain) {
			const std::vector<OutColumn> cols = {
			    {"measure", OutType::VARCHAR}, {"value", OutType::DOUBLE}, {"bound", OutType::DOUBLE}};
			if (Describing()) {
				columns_ = cols;
				return;
			}
		}
		Statement load = stmt;
		if (model) {
			load.target = model->spec_stmt.target;
		}
		Database db = LoadDatabase(h_, load, model.get(), opt_, Describing());
		OptimizeOutcome out;
		OptimizeShape shape;
		if (Describing()) {
			shape = DescribeOptimize(db, db.At(stmt.entity_table), stmt);
		} else {
			out = pql::RunOptimize(db, model.get(), stmt, Cancel());
			shape.choosing = out.choosing;
			shape.assigning = out.assigning;
			shape.lever_col = out.lever_col;
			shape.begin_is_timestamp = out.begin_is_timestamp;
			shape.has_plan = !out.plan.empty();
		}

		if (spec.explain) {
			Begin({{"measure", OutType::VARCHAR}, {"value", OutType::DOUBLE}, {"bound", OutType::DOUBLE}});
			const OutValue none = OutValue::Null(OutType::DOUBLE);
			Emit({OutValue::Text("objective"), OutValue::Double(out.objective), OutValue::Double(out.bound)});
			if (out.has_status_quo) {
				Emit({OutValue::Text("status quo"), OutValue::Double(out.status_quo), none});
			}
			for (size_t j = 0; j < spec.constraints.size(); j++) {
				if (out.assigning) {
					for (size_t r = 0; r < out.resources; r++) {
						Emit({OutValue::Text(spec.constraints[j].ToString() + " for " + out.choices[r].ToString()),
						      OutValue::Double(out.usage_per[j][r]),
						      OutValue::Double(out.caps_per[j * out.resources + r])});
					}
					continue;
				}
				Emit({OutValue::Text(spec.constraints[j].ToString()), OutValue::Double(out.usage[j]),
				      OutValue::Double(spec.constraints[j].limit.number)});
			}
			Emit({OutValue::Text("rows"), OutValue::Double((double)out.candidates), none});
			if (out.choosing) {
				const Ref &lever_ref = out.assigning ? spec.assign.lever : spec.lever;
				for (size_t k = 0; k < out.choices.size(); k++) {
					Emit({OutValue::Text(lever_ref.ToString() + " = " + out.choices[k].ToString()),
					      OutValue::Double((double)out.counts[k]), none});
				}
			} else {
				Emit({OutValue::Text("selected"), OutValue::Double((double)out.counts[1]), none});
			}
			return;
		}

		const Frame &entity = db.At(stmt.entity_table);
		const int key_col = EntityKeyColumn(db, entity);
		const OutType key_type = key_col >= 0 ? KeyOutType(entity.columns[(size_t)key_col]) : OutType::BIGINT;
		Statement eff = stmt;
		if (model && eff.anchor.name.empty() && !eff.anchor_is_literal) {
			eff.anchor = model->spec_stmt.anchor;
		}
		if (model) {
			eff.every = model->spec_stmt.every;
		}
		const bool generated_anchor = model && model->spec_stmt.every.present;
		const int anchor_out = !model                                        ? -1
		                       : (eff.anchor_is_literal || generated_anchor) ? -1
		                                                                     : ResolveAnchorColumn(entity, eff);
		const bool with_anchor =
		    model && (anchor_out >= 0 || ((eff.anchor_is_literal || generated_anchor) &&
		                                  (shape.has_plan || opt_.stable_shape || Describing())));
		OutType lever_type = OutType::VARCHAR;
		const Column *lever = shape.lever_col >= 0 ? &entity.columns[(size_t)shape.lever_col] : nullptr;
		if (lever) {
			switch (lever->type) {
			case ColType::CATEGORY:
				lever_type = OutType::VARCHAR;
				break;
			case ColType::INT64:
				lever_type = OutType::BIGINT;
				break;
			case ColType::BOOL:
				lever_type = OutType::BOOL;
				break;
			default:
				lever_type = OutType::DOUBLE;
				break;
			}
		}
		const bool lever_out = lever != nullptr || shape.assigning;
		auto lever_value = [&](int k) -> OutValue {
			const Literal &v = out.choices[(size_t)k];
			if (!lever) {
				return OutValue::Text(v.kind == Literal::Kind::STRING ? v.text : v.ToString());
			}
			switch (lever->type) {
			case ColType::CATEGORY:
				return OutValue::Text(v.text);
			case ColType::INT64:
				return OutValue::BigInt((int64_t)v.number);
			case ColType::BOOL:
				return OutValue::Bool(v.number != 0.0);
			default:
				return OutValue::Double(v.number);
			}
		};
		const OutType begin_type = shape.begin_is_timestamp ? OutType::TIMESTAMP : OutType::DOUBLE;
		std::vector<OutColumn> cols;
		cols.push_back({key_col >= 0 ? entity.columns[(size_t)key_col].name : std::string("entity"), key_type});
		if (with_anchor) {
			cols.push_back(
			    {anchor_out >= 0 ? entity.columns[(size_t)anchor_out].name : std::string("anchor"), OutType::TIMESTAMP});
		}
		if (lever_out) {
			cols.push_back({lever ? lever->name : stmt.optimize.assign.lever.name, lever_type});
		}
		if (model) {
			cols.push_back({"prediction", OutType::DOUBLE});
		}
		cols.push_back({"objective", OutType::DOUBLE});
		if (shape.assigning) {
			cols.push_back({"sequence", OutType::BIGINT});
			cols.push_back({"begin", begin_type});
			cols.push_back({"setup", OutType::DOUBLE});
			cols.push_back({"duration", OutType::DOUBLE});
		}
		Begin(cols);
		if (Describing()) {
			return;
		}
		std::vector<OutValue> row;
		for (const auto &r : out.plan) {
			row.clear();
			row.push_back(key_col < 0 ? OutValue::BigInt((int64_t)r.entity_row)
			                          : KeyValue(entity.columns[(size_t)key_col], r.entity_row));
			if (with_anchor) {
				row.push_back(OutValue::Timestamp((int64_t)r.anchor));
			}
			if (lever_out) {
				row.push_back(lever_value(r.choice));
			}
			if (model) {
				row.push_back(OutValue::Double(r.prediction));
			}
			row.push_back(OutValue::Double(r.objective));
			if (out.assigning) {
				const bool placed = r.sequence >= 0;
				row.push_back(placed ? OutValue::BigInt(r.sequence) : OutValue::Null(OutType::BIGINT));
				if (!placed) {
					row.push_back(OutValue::Null(begin_type));
				} else if (out.begin_is_timestamp) {
					row.push_back(OutValue::Timestamp((int64_t)std::llround(r.begin)));
				} else {
					row.push_back(OutValue::Double(r.begin));
				}
				row.push_back(placed ? OutValue::Double(r.setup) : OutValue::Null(OutType::DOUBLE));
				row.push_back(placed ? OutValue::Double(r.duration) : OutValue::Null(OutType::DOUBLE));
			}
			Emit(row);
		}
	}

	void RunShowModels() {
		Begin({{"model", OutType::VARCHAR},
		       {"target", OutType::VARCHAR},
		       {"entity", OutType::VARCHAR},
		       {"kind", OutType::VARCHAR},
		       {"features", OutType::BIGINT},
		       {"statement", OutType::VARCHAR}});
		if (Describing()) {
			return;
		}
		for (const auto &m : h_.models().List()) {
			Emit({OutValue::Text(m->name), OutValue::Text(m->spec_stmt.target.ToString()),
			      OutValue::Text(m->spec_stmt.entity_table),
			      OutValue::Text(m->target.classification ? "classification" : "regression"),
			      OutValue::BigInt(m->features.width), OutValue::Text(m->spec_stmt.ToString())});
		}
	}

	void RunDrop(Statement &stmt) {
		Begin({{"dropped", OutType::BOOL}});
		if (Describing()) {
			return;
		}
		const bool dropped = h_.models().Drop(stmt.model);
		if (!dropped && !stmt.if_exists) {
			throw InputError("pql: no model named '" + stmt.model + "'; use DROP MODEL IF EXISTS to ignore that");
		}
		Emit({OutValue::Bool(dropped)});
	}
};

} // namespace session

inline void Execute(const std::string &query, host::Host &h, host::ResultSink &sink,
                    const SessionOptions &opt = SessionOptions()) {
	SetThreads(h.Threads());
	session::Runner(h, opt).Execute(query, sink);
}

inline std::vector<host::OutColumn> Describe(const std::string &query, host::Host &h,
                                             const SessionOptions &opt = SessionOptions()) {
	return session::Runner(h, opt).Describe(query);
}

} // namespace pql
