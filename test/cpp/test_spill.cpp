#include "pql/pql.hpp"
#include "pql/serialize.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <random>
#include <unistd.h>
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

static size_t EntriesIn(const std::string &dir) {
	DIR *d = opendir(dir.c_str());
	size_t n = 0;
	while (dirent *e = readdir(d)) {
		n += std::strcmp(e->d_name, ".") != 0 && std::strcmp(e->d_name, "..") != 0;
	}
	closedir(d);
	return n;
}

static size_t OpenDescriptors() {
	size_t n = 0;
	for (int fd = 0; fd < 4096; fd++) {
		n += fcntl(fd, F_GETFD) != -1;
	}
	return n;
}

struct Run {
	TrainReport rep;
	std::string bytes;
	std::vector<Prediction> preds;
};

static Run TrainAndPredict(const Database &db, const char *train, const char *predict, const MatrixSpill &spill) {
	Run r;
	Model m;
	m.name = Parse(train).model;
	r.rep = TrainModel(db, Parse(train), m, CancelCheck(), nullptr, spill);
	r.bytes = SerializeModel(m);
	r.preds = RunPredict(db, m, Parse(predict));
	return r;
}

static int SpilledTrainingMatchesHeap(const char *label, const char *train, const char *predict,
                                      const std::string &dir) {
	const Database db = MakeDb(11);
	const Run heap = TrainAndPredict(db, train, predict, MatrixSpill());
	const size_t fds = OpenDescriptors();
	const Run spilled = TrainAndPredict(db, train, predict, MatrixSpill {dir, 1});
	int fails = 0;
	if (!SameBits(heap.rep.val_metric, spilled.rep.val_metric) ||
	    !SameBits(heap.rep.test_metric, spilled.rep.test_metric)) {
		printf("   FAIL %s: metrics differ, val %.17g vs %.17g, test %.17g vs %.17g\n", label, heap.rep.val_metric,
		       spilled.rep.val_metric, heap.rep.test_metric, spilled.rep.test_metric);
		fails++;
	}
	if (heap.bytes != spilled.bytes) {
		printf("   FAIL %s: serialized models differ\n", label);
		fails++;
	}
	size_t diff = heap.preds.size() == spilled.preds.size() ? 0 : 1;
	for (size_t i = 0; i < heap.preds.size() && i < spilled.preds.size(); i++) {
		diff += heap.preds[i].entity_row != spilled.preds[i].entity_row ||
		        !SameBits(heap.preds[i].value, spilled.preds[i].value);
	}
	if (diff) {
		printf("   FAIL %s: %zu predictions differ\n", label, diff);
		fails++;
	}
	if (EntriesIn(dir) != 0 || OpenDescriptors() != fds) {
		printf("   FAIL %s: the matrix file outlived the training\n", label);
		fails++;
	}
	printf("   %s: %zu training rows, val %.6f, %zu predictions, %s\n", label, heap.rep.n_train, heap.rep.val_metric,
	       heap.preds.size(), fails ? "DIFFER" : "identical");
	return fails;
}

static int CancelledTrainingLeavesNoFile(const std::string &dir) {
	const Database db = MakeDb(11);
	const size_t fds = OpenDescriptors();
	int calls = 0;
	const CancelCheck cancel = [&calls]() {
		if (++calls == 3) {
			throw std::runtime_error("cancelled");
		}
	};
	bool thrown = false;
	try {
		Model m;
		TrainModel(db, Parse("TRAIN MODEL c PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (epochs = 20)"),
		           m, cancel, nullptr, MatrixSpill {dir, 1});
	} catch (const std::runtime_error &) {
		thrown = true;
	}
	const bool clean = thrown && EntriesIn(dir) == 0 && OpenDescriptors() == fds;
	printf("   cancelled training: %s\n", clean ? "no file, no descriptor left" : "FAIL");
	return clean ? 0 : 1;
}

static int MissingSpillDirectoryIsAClearError() {
	const Database db = MakeDb(11);
	std::string message;
	try {
		Model m;
		TrainModel(db, Parse("TRAIN MODEL e PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (epochs = 2)"),
		           m, CancelCheck(), nullptr, MatrixSpill {"/nonexistent/pql-spill", 1});
	} catch (const std::runtime_error &ex) {
		message = ex.what();
	}
	const bool ok = message.find("/nonexistent/pql-spill") != std::string::npos && message.rfind("pql: ", 0) == 0;
	printf("   missing directory: %s\n", ok ? message.c_str() : "FAIL");
	return ok ? 0 : 1;
}

static int AppendsAcrossTheThresholdKeepEveryValue(const std::string &dir) {
	FloatBuffer buf(MatrixSpill {dir, 4096});
	std::vector<float> want;
	for (int i = 0; i < 100000; i++) {
		const float row[3] = {float(i), float(-i), float(i) * 0.5f};
		buf.Append(row, 3);
		want.insert(want.end(), row, row + 3);
	}
	const bool same = buf.Spilled() && buf.Size() == want.size() &&
	                  std::memcmp(buf.Data(), want.data(), want.size() * sizeof(float)) == 0;
	FloatBuffer moved = std::move(buf);
	const bool kept = moved.Spilled() && !buf.Spilled() && moved.Size() == want.size() && moved[299997] == 99999.0f;
	printf("   appends across the threshold: %s\n", same && kept ? "every value kept, moved intact" : "FAIL");
	return same && kept ? 0 : 1;
}

static int UnderTheThresholdStaysOnTheHeap(const std::string &dir) {
	FloatBuffer buf(MatrixSpill {dir, 1 << 20});
	buf.Reserve(1000);
	const float v = 1.0f;
	buf.Append(&v, 1);
	const bool ok = !buf.Spilled() && EntriesIn(dir) == 0;
	printf("   under the threshold: %s\n", ok ? "heap" : "FAIL");
	return ok ? 0 : 1;
}

int main() {
	char tmpl[] = "/tmp/pql-spill-test-XXXXXX";
	const char *made = mkdtemp(tmpl);
	if (!made) {
		printf("cannot create a temporary directory\n");
		return 1;
	}
	const std::string dir = made;
	int fails = 0;
	printf("== spill: training on a file-backed matrix gives the heap's bits\n");
	fails += SpilledTrainingMatchesHeap("mlp", "TRAIN MODEL f PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (epochs = 20)",
	                                    "PREDICT EXISTS(events) FOR users USING MODEL f", dir);
	fails += SpilledTrainingMatchesHeap("gbdt", "TRAIN MODEL g PREDICT SUM(events.amount) FOR users AT ts HORIZON 30 DAYS OPTIONS (arch = 'gbdt', trees = 40)",
	                                    "PREDICT SUM(events.amount) FOR users USING MODEL g", dir);
	fails += SpilledTrainingMatchesHeap("gbdt own text", "TRAIN MODEL tx PREDICT users.churned FOR users OPTIONS (arch = 'gbdt', trees = 20, text = 1)",
	                                    "PREDICT users.churned FOR users USING MODEL tx", dir);
	fails += SpilledTrainingMatchesHeap("auto", "TRAIN MODEL a PREDICT COUNT(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (arch = 'auto', epochs = 10, trees = 30, refit = 1)",
	                                    "PREDICT COUNT(events) FOR users USING MODEL a", dir);
	fails += SpilledTrainingMatchesHeap("sage", "TRAIN MODEL s PREDICT EXISTS(events) FOR users AT ts HORIZON 30 DAYS OPTIONS (epochs = 10, hidden = 16, arch = 'sage')",
	                                    "PREDICT EXISTS(events) FOR users USING MODEL s", dir);
	printf("== spill: the file never outlives the statement\n");
	fails += CancelledTrainingLeavesNoFile(dir);
	fails += MissingSpillDirectoryIsAClearError();
	printf("== spill: the buffer itself\n");
	fails += AppendsAcrossTheThresholdKeepEveryValue(dir);
	fails += UnderTheThresholdStaysOnTheHeap(dir);
	rmdir(dir.c_str());
	if (fails) {
		printf("%d spill test(s) FAILED\n", fails);
		return 1;
	}
	printf("all spill tests passed\n");
	return 0;
}
