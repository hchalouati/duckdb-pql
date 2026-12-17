#include "pql/pql.hpp"
#include "pql/serialize.hpp"
#include <cstdio>
#include <cstring>
#include <random>
using namespace pql;
static const double DAY = 86400.0 * 1e6;

static Column MakeCol(const char *name, ColType t, size_t n) {
	Column c;
	c.name = name;
	c.type = t;
	if (t == ColType::CATEGORY) {
		c.code.assign(n, 0u);
	} else {
		c.num.assign(n, 0.0);
	}
	c.valid.assign(n, 1);
	return c;
}

static Database MakeDb(uint32_t seed, size_t n_users = 400) {
	std::mt19937 rng(seed);
	std::uniform_real_distribution<double> U(0, 1);
	static const char *plans[] = {"basic", "premium", "trial"};
	Database db;
	Frame users;
	users.name = "users";
	Column uid = MakeCol("id", ColType::INT64, n_users);
	Column uts = MakeCol("ts", ColType::TIMESTAMP, n_users);
	Column ten = MakeCol("tenure", ColType::DOUBLE, n_users);
	Column plan = MakeCol("plan", ColType::CATEGORY, n_users);
	Column churn = MakeCol("churned", ColType::BOOL, n_users);
	Column bio = MakeCol("bio", ColType::CATEGORY, n_users);
	Column nick = MakeCol("nick", ColType::CATEGORY, n_users);
	static const char *syll[] = {"ka", "lo", "mi", "ne", "ru", "ta", "vo", "zi"};
	std::vector<double> rate(n_users), anchor(n_users);
	for (size_t i = 0; i < n_users; i++) {
		uid.num[i] = double(i);
		anchor[i] = (500.0 + U(rng) * 500.0) * DAY;
		uts.num[i] = anchor[i];
		rate[i] = U(rng);
		ten.num[i] = 100.0 + U(rng) * 900.0;
		plan.code[i] = plan.dict.Intern(plans[i % 3]);
		churn.num[i] = (rate[i] < 0.4) != (i % 3 == 2) ? 1.0 : 0.0;
		bio.code[i] = bio.dict.Intern(std::string(rate[i] < 0.4 ? "a quiet reader" : "a busy buyer") + " number " +
		                              std::to_string(i));
		nick.code[i] = nick.dict.Intern(std::string(syll[rng() % 8]) + syll[rng() % 8] + " " + syll[rng() % 8] + " " +
		                                std::to_string(i));
	}
	users.columns = {uid, uts, ten, plan, churn, bio, nick};
	users.nrows = n_users;

	std::vector<double> e_uid, e_ts, e_amt;
	for (size_t i = 0; i < n_users; i++) {
		const int n_past = int(rate[i] * 25.0);
		for (int k = 0; k < n_past; k++) {
			e_uid.push_back(double(i));
			e_ts.push_back(anchor[i] - U(rng) * 300.0 * DAY);
			e_amt.push_back(10.0 + U(rng) * 5.0);
		}
		if (U(rng) < rate[i]) {
			e_uid.push_back(double(i));
			e_ts.push_back(anchor[i] + (1.0 + U(rng) * 25.0) * DAY);
			e_amt.push_back(10.0 + U(rng) * 5.0);
		}
	}
	const size_t ne = e_uid.size();
	Frame ev;
	ev.name = "events";
	Column ei = MakeCol("id", ColType::INT64, ne);
	Column eu = MakeCol("user_id", ColType::INT64, ne);
	Column et = MakeCol("ts", ColType::TIMESTAMP, ne);
	Column ea = MakeCol("amount", ColType::DOUBLE, ne);
	for (size_t i = 0; i < ne; i++) {
		ei.num[i] = double(i);
		eu.num[i] = e_uid[i];
		et.num[i] = e_ts[i];
		ea.num[i] = e_amt[i];
	}
	ev.columns = {ei, eu, et, ea};
	ev.nrows = ne;

	db.tables.push_back(users);
	db.tables.push_back(ev);
	db.fks.push_back({"events", "user_id", "users", "id"});
	db.BuildLinks({});
	return db;
}

static bool SameBits(double a, double b) {
	return std::memcmp(&a, &b, sizeof(double)) == 0;
}

static int RoundTrip(const char *label, const char *train, const char *predict, bool resolve_split) {
	Database db = MakeDb(11);
	Statement st = Parse(train);
	if (resolve_split) {
		st.split.validate_from.kind = Literal::Kind::NUMBER;
		st.split.validate_from.number = 800.0 * DAY;
		st.split.test_from.kind = Literal::Kind::NUMBER;
		st.split.test_from.number = 900.0 * DAY;
	}
	Model m;
	m.name = st.model;
	TrainModel(db, st, m);
	m.table_schemas = {{"users", "main"}, {"events", "main"}};
	const std::string bytes = SerializeModel(m);
	const Model back = DeserializeModel(bytes);
	int fails = 0;
	if (SerializeModel(back) != bytes) {
		printf("   FAIL %s: re-serialized bytes differ\n", label);
		fails++;
	}
	if (back.spec_stmt.ToString() != m.spec_stmt.ToString()) {
		printf("   FAIL %s: statement differs\n", label);
		fails++;
	}
	if (resolve_split && back.spec_stmt.split.validate_from.number != 800.0 * DAY) {
		printf("   FAIL %s: resolved SPLIT literal lost\n", label);
		fails++;
	}
	const Statement ps = Parse(predict);
	const auto a = RunPredict(db, m, ps);
	const auto b = RunPredict(db, back, ps);
	size_t diff = a.size() == b.size() ? 0 : 1;
	for (size_t i = 0; i < a.size() && i < b.size(); i++) {
		if (a[i].entity_row != b[i].entity_row || !SameBits(a[i].anchor, b[i].anchor) ||
		    !SameBits(a[i].value, b[i].value)) {
			diff++;
		}
	}
	if (diff) {
		printf("   FAIL %s: %zu predictions differ after the round trip\n", label, diff);
		fails++;
	}
	printf("   %s: %zu bytes, %zu predictions, %s\n", label, bytes.size(), a.size(), diff ? "DIFFER" : "identical");
	return fails;
}

static int SameAcrossThreads(const char *label, const char *train, size_t n_users) {
	Database db = MakeDb(5, n_users);
	std::string bytes[2];
	size_t rows = 0;
	const int threads[2] = {1, 8};
	for (int k = 0; k < 2; k++) {
		SetThreads(threads[k]);
		Model m;
		const TrainReport rep = TrainModel(db, Parse(train), m);
		rows = rep.n_train;
		bytes[k] = SerializeModel(m);
	}
	SetThreads(0);
	const bool same = bytes[0] == bytes[1];
	printf("   %s: %zu training rows, 1 and 8 threads %s\n", label, rows, same ? "identical" : "DIFFER");
	if (!same) {
		printf("   FAIL %s: the model depends on the thread count\n", label);
	}
	return same ? 0 : 1;
}

int main() {
	int fails = 0;
	printf("== threads: the same model whatever the thread count\n");
	fails += SameAcrossThreads("gbdt past labels", "TRAIN MODEL t1 PREDICT events.amount FOR events AT ts HORIZON 30 DAYS OPTIONS (arch = 'gbdt', trees = 30)", 30000);
	fails += SameAcrossThreads("auto exists", "TRAIN MODEL t2 PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (arch = 'auto', epochs = 5, trees = 30)", 6000);
	printf("== round trip: predictions bit-identical after serialize/deserialize\n");
	fails += RoundTrip("mlp forecast",
	                   "TRAIN MODEL f PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (epochs = 20)",
	                   "PREDICT EXISTS(events) FOR users USING MODEL f", false);
	fails += RoundTrip("gbdt forecast",
	                   "TRAIN MODEL g PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (arch = 'gbdt', trees = 40)",
	                   "PREDICT EXISTS(events) FOR users USING MODEL g", false);
	fails += RoundTrip("gbdt sum with split",
	                   "TRAIN MODEL gs PREDICT SUM(events.amount) FOR users AT ts HORIZON 30 DAYS "
	                   "SPLIT TEMPORAL VALIDATE FROM '1972-03-11' TEST FROM '1972-06-19' OPTIONS (arch = 'gbdt')",
	                   "PREDICT SUM(events.amount) FOR users WHERE plan = 'premium' USING MODEL gs", true);
	fails += RoundTrip("auto sum with split",
	                   "TRAIN MODEL au PREDICT SUM(events.amount) FOR users AT ts HORIZON 30 DAYS "
	                   "SPLIT TEMPORAL VALIDATE FROM '1972-03-11' TEST FROM '1972-06-19' OPTIONS (arch = 'auto', epochs = 10)",
	                   "PREDICT SUM(events.amount) FOR users USING MODEL au", true);
	fails += RoundTrip("mlp sum with split",
	                   "TRAIN MODEL s PREDICT SUM(events.amount) FOR users AT ts HORIZON 30 DAYS "
	                   "SPLIT TEMPORAL VALIDATE FROM '1972-03-11' TEST FROM '1972-06-19' OPTIONS (epochs = 10)",
	                   "PREDICT SUM(events.amount) FOR users WHERE plan = 'premium' USING MODEL s", true);
	fails += RoundTrip("gbdt past labels",
	                   "TRAIN MODEL lh PREDICT events.amount FOR events AT ts HORIZON 30 DAYS "
	                   "OPTIONS (arch = 'gbdt', trees = 20)",
	                   "PREDICT events.amount FOR events WHERE user_id = 3 USING MODEL lh", false);
	{
		Database db = MakeDb(11);
		Model m;
		TrainModel(db, Parse("TRAIN MODEL lh PREDICT events.amount FOR events AT ts HORIZON 30 DAYS OPTIONS (arch = 'gbdt', trees = 20)"), m);
		if (m.features.label_hists.size() != 1 || m.features.label_hists[0].key != "user_id") {
			printf("   FAIL gbdt past labels: expected one label history keyed by user_id\n");
			fails++;
		}
	}
	fails += RoundTrip("gbdt own text",
	                   "TRAIN MODEL tx PREDICT users.churned FOR users OPTIONS (arch = 'gbdt', trees = 20, text = 1)",
	                   "PREDICT users.churned FOR users USING MODEL tx", false);
	fails += RoundTrip("gbdt parent text",
	                   "TRAIN MODEL tp PREDICT events.amount FOR events AT ts HORIZON 30 DAYS "
	                   "OPTIONS (arch = 'gbdt', trees = 20, text = 1)",
	                   "PREDICT events.amount FOR events WHERE user_id < 20 USING MODEL tp", false);
	{
		Database db;
		db.tables.push_back(MakeDb(11).tables[0]);
		db.BuildLinks({});
		Model off, on;
		const TrainReport a = TrainModel(db, Parse("TRAIN MODEL a PREDICT users.churned FOR users OPTIONS (arch = 'gbdt', trees = 20, text = 0)"), off);
		const TrainReport b = TrainModel(db, Parse("TRAIN MODEL b PREDICT users.churned FOR users OPTIONS (arch = 'gbdt', trees = 20, text = 1)"), on);
		if (on.features.text_cols.size() != 1 || on.features.text_cols[0].name != "bio" || !off.features.text_cols.empty() ||
		    !(b.val_metric > a.val_metric + 0.05)) {
			printf("   FAIL text: expected one text column lifting validation, got %zu and %.3f vs %.3f\n",
			       on.features.text_cols.size(), b.val_metric, a.val_metric);
			fails++;
		}
	}
	fails += RoundTrip("mlp attribute",
	                   "TRAIN MODEL a PREDICT users.churned FOR users EXCLUDE (tenure) OPTIONS (epochs = 10)",
	                   "PREDICT users.churned FOR users USING MODEL a", false);
	fails += RoundTrip("sage one hop",
	                   "TRAIN MODEL g PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS "
	                   "OPTIONS (epochs = 10, arch = 'sage')",
	                   "PREDICT EXISTS(events) FOR users USING MODEL g", false);
	fails += RoundTrip("sage two hops",
	                   "TRAIN MODEL g2 PREDICT COUNT(events) FOR users AT ts HORIZON 30 DAYS "
	                   "OPTIONS (epochs = 5, arch = 'sage', layers = 2)",
	                   "PREDICT COUNT(events) FOR users USING MODEL g2", false);

	printf("== corrupt artifacts are refused\n");
	{
		Database db = MakeDb(3, 120);
		Statement st = Parse("TRAIN MODEL c PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (epochs = 2)");
		Model m;
		m.name = "c";
		TrainModel(db, st, m);
		const std::string bytes = SerializeModel(m);
		int refused = 0;
		const std::string cases[] = {bytes.substr(0, bytes.size() / 2), bytes + "x", std::string("XXXX") + bytes.substr(4),
		                             std::string()};
		for (const auto &c : cases) {
			try {
				DeserializeModel(c);
			} catch (const std::exception &) {
				refused++;
			}
		}
		if (refused != 4) {
			printf("   FAIL: %d of 4 corrupt artifacts refused\n", refused);
			fails++;
		} else {
			printf("   4 of 4 refused\n");
		}
	}
	printf("== artifacts whose learner does not fit its features are refused\n");
	{
		Database db = MakeDb(3, 120);
		auto refused = [](Model &m) {
			try {
				DeserializeModel(SerializeModel(m));
			} catch (const std::exception &) {
				return true;
			}
			return false;
		};
		Model mlp;
		TrainModel(db, Parse("TRAIN MODEL c PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (epochs = 2)"), mlp);
		static_cast<MlpLearner &>(*mlp.learner).hidden = 2000;
		Model loop, wide;
		const char *gbdt = "TRAIN MODEL g PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (arch = 'gbdt', trees = 5)";
		TrainModel(db, Parse(gbdt), loop);
		TrainModel(db, Parse(gbdt), wide);
		auto &ln = static_cast<GbdtLearner &>(*loop.learner).nodes;
		auto &wn = static_cast<GbdtLearner &>(*wide.learner).nodes;
		ln[0].left = 0;
		wn[0].feature = wide.features.width;
		const bool ok = ln[0].feature >= 0 && wn[0].feature >= 0 && refused(mlp) && refused(loop) && refused(wide);
		if (!ok) {
			printf("   FAIL: an oversized network, a cyclic tree or a split on a missing feature was accepted\n");
			fails++;
		} else {
			printf("   3 of 3 refused\n");
		}
	}
	printf("== damaged artifacts never break a prediction\n");
	{
		Database db = MakeDb(3, 120);
		const Statement ps = Parse("PREDICT COUNT(events) FOR users USING MODEL c");
		const int32_t edges[] = {-1, 0, 1, 2, 7, 64, 1000, 1 << 20, 0x7fffffff, (int32_t)0x80000000};
		for (const char *opts : {"arch = 'mlp', epochs = 2", "arch = 'gbdt', trees = 3", "arch = 'sage', epochs = 2",
		                         "arch = 'sage', layers = 2, epochs = 2"}) {
			Model m;
			m.name = "c";
			TrainModel(db, Parse(std::string("TRAIN MODEL c PREDICT COUNT(events) FOR users AT ts HORIZON 30 DAYS "
			                                 "OPTIONS (text = 0, ") + opts + ")"), m);
			const std::string bytes = SerializeModel(m);
			std::mt19937 rng(7);
			int accepted = 0;
			for (int it = 0; it < 300; it++) {
				std::string b = bytes;
				const size_t pos = 8 + rng() % (b.size() - 12);
				if (rng() % 2) {
					b[pos] = (char)(rng() & 0xff);
				} else {
					std::memcpy(&b[pos], &edges[rng() % 10], 4);
				}
				Model back;
				try {
					back = DeserializeModel(b);
				} catch (const std::exception &) {
					continue;
				}
				accepted++;
				try {
					RunPredict(db, back, ps);
				} catch (const std::exception &) {
				}
			}
			printf("   %s: 300 damaged, %d loaded, none crashed\n", opts, accepted);
		}
	}
	printf("== a numeric column that became text, or a graph model asked for another table, is refused\n");
	{
		auto as_text = [](Database &db, const char *table, const char *col) {
			Frame &f = db.tables[(size_t)db.Find(table)];
			Column &c = f.columns[(size_t)f.Find(col)];
			c.type = ColType::CATEGORY;
			c.num.clear();
			c.code.assign(f.nrows, c.dict.Intern("x"));
		};
		auto refused = [](const Database &db, const Model &m, const char *predict) {
			try {
				RunPredict(db, m, Parse(predict));
			} catch (const std::exception &) {
				return true;
			}
			return false;
		};
		const Database base = MakeDb(3, 120);
		const char *ps = "PREDICT COUNT(events) FOR users USING MODEL c";
		int refusals = 0, cases = 0;
		for (const char *opts : {"arch = 'mlp', epochs = 2", "arch = 'sage', epochs = 2"}) {
			Model m;
			m.name = "c";
			TrainModel(base, Parse(std::string("TRAIN MODEL c PREDICT COUNT(events) FOR users AT ts HORIZON 30 DAYS "
			                                   "OPTIONS (text = 0, ") + opts + ")"), m);
			const std::vector<std::pair<const char *, const char *>> columns = {
			    {"users", "tenure"}, {"events", "amount"}, {"users", "ts"}};
			for (const auto &tc : columns) {
				Database db = base;
				as_text(db, tc.first, tc.second);
				cases++;
				refusals += refused(db, m, ps);
			}
		}
		{
			Database db = base;
			as_text(db, "users", "ts");
			Model m;
			cases++;
			try {
				TrainModel(db, Parse("TRAIN MODEL t PREDICT COUNT(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (epochs = 2)"), m);
			} catch (const std::exception &) {
				refusals++;
			}
		}
		Model g;
		g.name = "c";
		TrainModel(base, Parse("TRAIN MODEL c PREDICT COUNT(events) FOR users AT ts HORIZON 30 DAYS "
		                       "OPTIONS (text = 0, arch = 'sage', epochs = 2)"), g);
		auto &sg = static_cast<SageLearner &>(*g.learner);
		sg.spec.nodes[(size_t)sg.spec.entity_node].table_name = "events";
		cases++;
		refusals += refused(base, g, ps);
		if (refusals != cases) {
			printf("   FAIL: %d of %d refused\n", refusals, cases);
			fails++;
		} else {
			printf("   %d of %d refused\n", refusals, cases);
		}
	}
	printf(fails ? "%d failed\n" : "all serialize tests passed\n", fails);
	return fails ? 1 : 0;
}
