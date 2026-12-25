#include <iostream>
#include <stdexcept>

#if ECC_PLACEOPT_HAS_IECO
#include <ieco/eco_session.hpp>
#endif

#if ECC_PLACEOPT_HAS_ABC
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wredundant-decls"
#include "misc/util/abc_namespaces.h"
#include "base/abc/abc.h"
#include "base/main/abcapis.h"
#include "base/main/mainInt.h"
#pragma GCC diagnostic pop
#endif

namespace {

void check(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}

}  // namespace

int main() {
#if !ECC_PLACEOPT_HAS_IECO
  throw std::runtime_error("ECC_PLACEOPT_HAS_IECO must be 1");
#else
  {
    ieco::EcoSession session;
    int moves = 0;
    struct Listener final : ieco::DesignEventListener {
      int* moves_ptr = nullptr;
      void onInstMoved(ieco::InstId, ieco::PointDbu, ieco::Orient, ieco::PointDbu, ieco::Orient) override {
        ++(*moves_ptr);
      }
    } listener;
    listener.moves_ptr = &moves;
    session.eventBus().subscribe(&listener);
    session.eventBus().emitInstMoved(0, {0, 0}, ieco::Orient::kN, {10, 0}, ieco::Orient::kFS);
    check(moves == 1, "iECO EventBus delivery across ecc-placeopt link boundary");

    check(session.routing().attachFromGlobalRoute(), "iECO routing attach");
    session.eventBus().emitPinConnected(1, 7);
    check(session.routing().dirtyNetCount() == 1, "iECO routing dirty tracking");
    session.flushAllAndDetach();
    check(!session.routing().isAttached(), "iECO flushAllAndDetach");
    session.eventBus().unsubscribe(&listener);
  }
#endif

#if ECC_PLACEOPT_HAS_ABC
  {
    abc::Abc_Start();
    abc::Abc_Frame_t* pAbc = abc::Abc_FrameGetGlobalFrame();
    check(pAbc != nullptr, "ABC global frame initialized");
    check(abc::Cmd_CommandExecute(pAbc, "read_truth 1000") == 0, "ABC read_truth");
    check(abc::Cmd_CommandExecute(pAbc, "strash") == 0, "ABC strash");
    check(abc::Cmd_CommandExecute(pAbc, "balance") == 0, "ABC balance");
    abc::Abc_Ntk_t* ntk = abc::Abc_FrameReadNtk(pAbc);
    check(ntk != nullptr && abc::Abc_NtkNodeNum(ntk) >= 1, "ABC synthesized AIG network");
    abc::Abc_Stop();
  }
#endif

  std::cout << "test_ieco_abc_smoke PASSED\n";
  return 0;
}
