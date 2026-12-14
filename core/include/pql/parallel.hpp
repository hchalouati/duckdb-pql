// Part of PQL; include "pql/pql.hpp", which brings in every part in order.
#pragma once

#include "pql/common.hpp"

#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#ifndef _WIN32
#include <pthread.h>
#include <signal.h>
#endif

namespace pql {

inline std::atomic<int> &ThreadSetting() {
	static std::atomic<int> n {0};
	return n;
}

inline void SetThreads(int n) {
	ThreadSetting().store(n);
}

inline int Threads() {
	int n = ThreadSetting().load();
	if (n <= 0) {
		n = (int)std::thread::hardware_concurrency();
	}
	return std::max(1, std::min(n, 256));
}

class WorkerPool {
public:
	static WorkerPool &Get() {
		static WorkerPool pool;
		return pool;
	}

	void Run(size_t tasks, const std::function<void(size_t)> &fn) {
		const size_t want = std::min<size_t>((size_t)Threads(), tasks);
		if (want <= 1 || in_worker_) {
			for (size_t t = 0; t < tasks; t++) {
				fn(t);
			}
			return;
		}
		std::lock_guard<std::mutex> run_guard(run_mu_);
		Grow(want - 1);
		{
			std::lock_guard<std::mutex> lk(mu_);
			job_ = &fn;
			tasks_ = tasks;
			next_.store(0);
			done_ = 0;
			error_ = nullptr;
			active_ = want - 1;
			generation_++;
		}
		cv_.notify_all();
		Drain(fn, tasks);
		std::unique_lock<std::mutex> lk(mu_);
		done_cv_.wait(lk, [&] { return done_ == tasks_ && busy_ == 0; });
		job_ = nullptr;
		if (error_) {
			std::exception_ptr e = error_;
			error_ = nullptr;
			std::rethrow_exception(e);
		}
	}

	~WorkerPool() {
		{
			std::lock_guard<std::mutex> lk(mu_);
			stop_ = true;
		}
		cv_.notify_all();
		for (auto &t : threads_) {
			t.join();
		}
	}

private:
	WorkerPool() = default;

	void Grow(size_t n) {
		if (threads_.size() >= n) {
			return;
		}
#ifndef _WIN32
		// A database delivers signals to its own thread: a worker that took one would run its handler mid-loop.
		sigset_t all, old;
		sigfillset(&all);
		pthread_sigmask(SIG_SETMASK, &all, &old);
#endif
		while (threads_.size() < n) {
			const size_t id = threads_.size();
			threads_.emplace_back([this, id] { Loop(id); });
		}
#ifndef _WIN32
		pthread_sigmask(SIG_SETMASK, &old, nullptr);
#endif
	}

	void Drain(const std::function<void(size_t)> &job, size_t tasks) {
		for (;;) {
			const size_t t = next_.fetch_add(1);
			if (t >= tasks) {
				return;
			}
			try {
				job(t);
			} catch (...) {
				std::lock_guard<std::mutex> lk(mu_);
				if (!error_) {
					error_ = std::current_exception();
				}
			}
			std::lock_guard<std::mutex> lk(mu_);
			if (++done_ == tasks) {
				done_cv_.notify_all();
			}
		}
	}

	void Loop(size_t id) {
		in_worker_ = true;
		uint64_t seen = 0;
		for (;;) {
			const std::function<void(size_t)> *job;
			size_t tasks;
			{
				std::unique_lock<std::mutex> lk(mu_);
				cv_.wait(lk, [&] { return stop_ || (generation_ != seen && id < active_); });
				if (stop_) {
					return;
				}
				seen = generation_;
				if (!job_) {
					continue;
				}
				job = job_;
				tasks = tasks_;
				busy_++;
			}
			Drain(*job, tasks);
			std::lock_guard<std::mutex> lk(mu_);
			if (--busy_ == 0) {
				done_cv_.notify_all();
			}
		}
	}

	std::mutex run_mu_, mu_;
	std::condition_variable cv_, done_cv_;
	std::vector<std::thread> threads_;
	const std::function<void(size_t)> *job_ = nullptr;
	size_t tasks_ = 0, done_ = 0, active_ = 0, busy_ = 0;
	std::atomic<size_t> next_ {0};
	uint64_t generation_ = 0;
	std::exception_ptr error_;
	bool stop_ = false;
	static thread_local bool in_worker_;
};

inline thread_local bool WorkerPool::in_worker_ = false;

template <class F>
inline void ParallelFor(size_t n, size_t grain, F &&fn) {
	if (n == 0) {
		return;
	}
	const size_t threads = (size_t)Threads();
	const size_t chunks = std::max<size_t>(1, std::min(threads * 4, (n + grain - 1) / std::max<size_t>(1, grain)));
	const size_t step = (n + chunks - 1) / chunks;
	const std::function<void(size_t)> task = [&](size_t c) {
		const size_t b = c * step;
		if (b < n) {
			fn(b, std::min(n, b + step));
		}
	};
	WorkerPool::Get().Run(chunks, task);
}

} // namespace pql
