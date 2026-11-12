#pragma once
// Bounded optional CPU preparation. Jobs own source snapshots and compiler
// resources, never raw engine pointers or GPU modules. No engine uses this yet.
#include "hip_rtc_cache.hpp"
#include <condition_variable>
#include <deque>
#include <map>
#include <optional>
#include <thread>

namespace turbomace::hip_detail::rtc {

class PreparationOwner {
 public:
  struct State {uint64_t id;std::atomic<bool> canceled{false};explicit State(uint64_t i):id(i){}};
  PreparationOwner():state_(std::make_shared<State>(next_.fetch_add(1))){}
  PreparationOwner(const PreparationOwner&)=delete;PreparationOwner& operator=(const PreparationOwner&)=delete;
  PreparationOwner(PreparationOwner&&)=default;
  PreparationOwner& operator=(PreparationOwner&& other) noexcept {cancel();state_=std::move(other.state_);return *this;}
  ~PreparationOwner(){cancel();}
  // Suppress publication of this owner's results. A running compiler cannot be
  // interrupted; use queue.drop(owner) to wake queue waiters immediately.
  void cancel() noexcept {if(state_)state_->canceled=true;}
 private:
  inline static std::atomic<uint64_t> next_{1};
  std::shared_ptr<State> state_;
  friend class PreparationQueue;
};

class PreparationQueue {
 public:
  struct Ticket {uint64_t owner;std::string key;};
  struct Result {std::shared_ptr<const cache::Prepared> prepared;std::string error;};
  PreparationQueue(std::shared_ptr<CompilerLibrary> compiler,cache::Fingerprints fingerprints,cache::Store store,
                   size_t workers,size_t max_jobs,size_t retained_source_and_code_bytes)
      :compiler_(std::move(compiler)),fingerprints_(std::move(fingerprints)),store_(std::move(store)),
       max_jobs_(max_jobs),max_bytes_(retained_source_and_code_bytes) {
    if(!compiler_ || workers>8 || !max_jobs || max_jobs>1024 || !max_bytes_)
      throw std::invalid_argument("invalid bounded HIPRTC preparation limits");
    fingerprints_.validate();
    check(*compiler_,compiler_->api.version(&major_,&minor_),"prewarm version");
    try {for(size_t i=0;i<workers;++i)threads_.emplace_back([this]{worker();});}
    catch(...){stop();throw;}
  }
  PreparationQueue(const PreparationQueue&)=delete;PreparationQueue& operator=(const PreparationQueue&)=delete;
  ~PreparationQueue(){stop();}

  std::optional<Ticket> submit(const PreparationOwner& owner,const Request& request) {
    if(!owner.state_ || owner.state_->canceled)return {};
    const auto key=cache::key(request,major_,minor_,fingerprints_).hex();
    size_t bytes=0;
    auto add=[&](const std::string& text){if(text.size()>max_bytes_-bytes)return false;bytes+=text.size();return true;};
    if(!add(request.source)||!add(request.name)||!add(request.target)||!add(request.precision))return {};
    for(const auto& header:request.headers)if(!add(header.name)||!add(header.source))return {};
    std::lock_guard lock(mutex_);prune();done_.notify_all();
    if(stopping_ || threads_.empty() || owner.state_->canceled)return {};
    Ticket ticket{owner.state_->id,key};const auto id=std::make_pair(ticket.owner,ticket.key);
    if(jobs_.count(id))return ticket;
    if(jobs_.size()>=max_jobs_ || bytes>max_bytes_-retained_)return {};
    auto job=std::make_shared<Job>();job->owner=owner.state_;job->request=request;job->bytes=bytes;job->id=id;
    // Publish into both containers before charging the retained-byte budget.
    jobs_.emplace(id,job);
    try{pending_.push_back(job);}catch(...){jobs_.erase(id);throw;}
    retained_+=bytes;work_.notify_one();return ticket;
  }
  Result take(const Ticket& ticket) {
    std::unique_lock lock(mutex_);const auto id=std::make_pair(ticket.owner,ticket.key);
    done_.wait(lock,[&]{auto it=jobs_.find(id);return stopping_ || it==jobs_.end() || it->second->ready || it->second->owner->canceled;});
    auto it=jobs_.find(id);
    if(it==jobs_.end())return {{},"preparation canceled or already consumed"};
    auto job=it->second;
    if(job->owner->canceled){prune();return {{},"preparation canceled"};}
    Result result{job->result,job->error};retained_-=job->bytes;jobs_.erase(it);return result;
  }
  void drop(PreparationOwner& owner) {
    owner.cancel();std::lock_guard lock(mutex_);prune();done_.notify_all();work_.notify_all();
  }
  void drain(const PreparationOwner& owner) {
    if(!owner.state_)return;
    std::unique_lock lock(mutex_);
    done_.wait(lock,[&]{return std::none_of(jobs_.begin(),jobs_.end(),[&](const auto& entry){return entry.first.first==owner.state_->id && !entry.second->ready;});});
  }
  size_t retained_bytes() const {std::lock_guard lock(mutex_);return retained_;}

 private:
  using Id=std::pair<uint64_t,std::string>;
  struct Job {
    Id id;std::shared_ptr<PreparationOwner::State> owner;Request request;
    size_t bytes=0;bool running=false,ready=false;
    std::shared_ptr<const cache::Prepared> result;std::string error;
  };
  std::shared_ptr<CompilerLibrary> compiler_;
  cache::Fingerprints fingerprints_;
  cache::Store store_;
  const size_t max_jobs_,max_bytes_;
  int major_=0,minor_=0;
  mutable std::mutex mutex_;
  std::condition_variable work_,done_;
  std::map<Id,std::shared_ptr<Job>> jobs_;
  std::deque<std::shared_ptr<Job>> pending_;
  std::vector<std::thread> threads_;
  size_t retained_=0;bool stopping_=false;
  void prune() {
    for(auto it=jobs_.begin();it!=jobs_.end();){
      if(it->second->owner->canceled && !it->second->running){retained_-=it->second->bytes;it=jobs_.erase(it);}
      else ++it;
    }
    std::erase_if(pending_,[](const auto& job){return job->owner->canceled.load();});
  }
  void stop() noexcept {
    {std::lock_guard lock(mutex_);stopping_=true;pending_.clear();jobs_.clear();retained_=0;}
    work_.notify_all();done_.notify_all();for(auto& thread:threads_)if(thread.joinable())thread.join();
  }
  void worker() {
    for(;;){
      std::shared_ptr<Job> job;
      {
        std::unique_lock lock(mutex_);work_.wait(lock,[&]{return stopping_ || !pending_.empty();});
        if(stopping_)return;
        prune();done_.notify_all();if(pending_.empty())continue;
        job=pending_.front();pending_.pop_front();job->running=true;
      }
      std::shared_ptr<const cache::Prepared> result;std::string error;
      try{result=std::make_shared<cache::Prepared>(cache::compile_cached(compiler_,job->request,fingerprints_,store_));}
      catch(const std::exception& e){try{error=e.what();}catch(...){error="compile failed";}}
      catch(...){error="compile failed";}
      {
        std::lock_guard lock(mutex_);auto found=jobs_.find(job->id);
        if(found!=jobs_.end()){
          retained_-=job->bytes;job->bytes=0;job->request=Request{};job->running=false;
          if(stopping_ || job->owner->canceled){jobs_.erase(found);}
          else{
            if(result && result->object.bytes.size()<=max_bytes_-retained_){
              job->bytes=result->object.bytes.size();retained_+=job->bytes;job->result=std::move(result);
            }else if(result){error="preparation code budget exceeded";}
            job->error=std::move(error);job->ready=true;
          }
        }
      }
      done_.notify_all();
    }
  }
};

} // namespace turbomace::hip_detail::rtc
