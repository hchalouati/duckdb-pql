#pragma once

#include "pql/common.hpp"

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace pql {

struct MatrixSpill {
	std::string dir;
	size_t over_bytes = 0;
	std::string prefix = "pql-matrix-";
};

class FloatBuffer {
public:
	FloatBuffer() = default;
	explicit FloatBuffer(MatrixSpill spill) : spill_(std::move(spill)) {
	}
	FloatBuffer(const FloatBuffer &) = delete;
	FloatBuffer &operator=(const FloatBuffer &) = delete;
	FloatBuffer(FloatBuffer &&other) noexcept {
		Take(other);
	}
	FloatBuffer &operator=(FloatBuffer &&other) noexcept {
		if (this != &other) {
			Release();
			Take(other);
		}
		return *this;
	}
	~FloatBuffer() {
		Release();
	}

	float *Data() {
		return data_;
	}
	const float *Data() const {
		return data_;
	}
	size_t Size() const {
		return size_;
	}
	bool Spilled() const {
		return fd_ >= 0;
	}
	float &operator[](size_t i) {
		return data_[i];
	}
	const float &operator[](size_t i) const {
		return data_[i];
	}

	void Reserve(size_t n) {
		if (n <= capacity_) {
			return;
		}
		if (Spilled() || (spill_.over_bytes > 0 && n * sizeof(float) > spill_.over_bytes)) {
			MapFile(n);
			return;
		}
		std::unique_ptr<float[]> grown(new float[n]);
		if (size_ > 0) {
			std::memcpy(grown.get(), data_, size_ * sizeof(float));
		}
		heap_ = std::move(grown);
		data_ = heap_.get();
		capacity_ = n;
	}
	void Append(const float *values, size_t n) {
		if (size_ + n > capacity_) {
			Reserve(std::max(size_ + n, capacity_ * 2));
		}
		if (n > 0) {
			std::memcpy(data_ + size_, values, n * sizeof(float));
		}
		size_ += n;
	}
	void Shrink(size_t n) {
		size_ = std::min(size_, n);
	}

private:
	void Take(FloatBuffer &other) {
		spill_ = std::move(other.spill_);
		heap_ = std::move(other.heap_);
		data_ = other.data_;
		size_ = other.size_;
		capacity_ = other.capacity_;
		fd_ = other.fd_;
		other.data_ = nullptr;
		other.size_ = other.capacity_ = 0;
		other.fd_ = -1;
	}

#ifdef _WIN32
	void MapFile(size_t) {
		throw std::runtime_error("pql: the training matrix cannot be spilled to a file on Windows");
	}
	void Release() {
	}
#else
	void MapFile(size_t n) {
		const int fd = fd_ >= 0 ? fd_ : OpenTempFile();
		const size_t bytes = n * sizeof(float);
		int err = Allocate(fd, bytes);
		void *mapped = MAP_FAILED;
		if (err == 0) {
			mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
			err = mapped == MAP_FAILED ? errno : 0;
		}
		if (err != 0) {
			if (fd != fd_) {
				close(fd);
			}
			throw std::runtime_error("pql: cannot size the training matrix file in '" + spill_.dir + "' to " +
			                         std::to_string(bytes) + " bytes: " + std::strerror(err));
		}
		if (fd_ >= 0) {
			munmap(data_, capacity_ * sizeof(float));
		} else {
			if (size_ > 0) {
				std::memcpy(mapped, data_, size_ * sizeof(float));
			}
			heap_.reset();
			fd_ = fd;
		}
		data_ = static_cast<float *>(mapped);
		capacity_ = n;
	}

	int OpenTempFile() const {
		if (spill_.dir.empty()) {
			throw std::runtime_error("pql: the training matrix is over the spill threshold but no spill directory "
			                         "is set");
		}
		std::string path = spill_.dir + "/" + spill_.prefix + "XXXXXX";
		const int fd = mkstemp(&path[0]);
		if (fd < 0) {
			throw std::runtime_error("pql: cannot create a training matrix file in '" + spill_.dir +
			                         "': " + std::strerror(errno));
		}
		if (unlink(path.c_str()) != 0) {
			const int err = errno;
			close(fd);
			throw std::runtime_error("pql: cannot unlink the training matrix file '" + path +
			                         "': " + std::strerror(err));
		}
		return fd;
	}

	// Reserving the blocks makes a full disk fail here rather than raise SIGBUS on the first write to the page.
	static int Allocate(int fd, size_t bytes) {
#ifdef __APPLE__
		struct stat st;
		if (fstat(fd, &st) != 0) {
			return errno;
		}
		if ((off_t)bytes > st.st_size) {
			fstore_t store {F_ALLOCATEALL, F_PEOFPOSMODE, 0, (off_t)bytes - st.st_size, 0};
			if (fcntl(fd, F_PREALLOCATE, &store) != 0) {
				return errno;
			}
		}
		return ftruncate(fd, (off_t)bytes) == 0 ? 0 : errno;
#else
		return posix_fallocate(fd, 0, (off_t)bytes);
#endif
	}

	void Release() {
		if (fd_ >= 0) {
			if (data_) {
				munmap(data_, capacity_ * sizeof(float));
			}
			close(fd_);
			fd_ = -1;
		}
		heap_.reset();
		data_ = nullptr;
		size_ = capacity_ = 0;
	}
#endif

	MatrixSpill spill_;
	std::unique_ptr<float[]> heap_;
	float *data_ = nullptr;
	size_t size_ = 0;
	size_t capacity_ = 0;
	int fd_ = -1;
};

} // namespace pql
