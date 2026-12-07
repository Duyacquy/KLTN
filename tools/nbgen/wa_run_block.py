        # ===================== [WA] =====================
        # Các lần đánh giá của bản gốc (dev mỗi epoch, test khi dev tăng) giữ nguyên; mọi lần đánh giá THÊM
        # (test ở epoch dev không tăng, SWA) bọc trong keep_rng() -> quỹ đạo train giống hệt bản gốc.
        # Không dừng sớm: chạy đủ MAX_RUN_EPOCHS; early stopping gốc được mô phỏng lại ở cell tổng hợp.
        run_epochs = 1 if self.config.debug else min(epochs, MAX_RUN_EPOCHS)
        self.bert_init = {k: v.detach().cpu().clone() for k, v in self.model.bert.state_dict().items()}   # θ0 cho WiSE-FT
        self.wa_rows, self.wa_preds = [], {}
        swa_sum = None
        for epoch in range(run_epochs):
            e = epoch + 1
            train_loss = self.train_iter()
            dev_macro_f1, dev_loss, _, _, _ = self.evaluate_iter(mode='dev')
            if dev_macro_f1 > self.best_dev_f1:                                   # như bản gốc
                self.best_dev_f1 = dev_macro_f1
                test_macro_f1, _, trues, preds, types = self.evaluate_iter(mode='test')
            else:
                with keep_rng():
                    test_macro_f1, _, trues, preds, types = self.evaluate_iter(mode='test')
            self.trues, self.types = np.asarray(trues), list(types)
            self.wa_preds[('epoch', e)] = np.asarray(preds)

            # SWA: trung bình đều trọng số cuối các epoch 1..e
            sd = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            if swa_sum is None:
                swa_sum = {k: v.float().clone() for k, v in sd.items()}
            else:
                for k in sd:
                    swa_sum[k] += sd[k].float()
            with keep_rng():
                self.model.load_state_dict({k: (swa_sum[k] / e).to(sd[k].dtype) for k in sd})
                swa_dev, _, _, _, _ = self.evaluate_iter(mode='dev')
                swa_test, _, _, swa_preds, _ = self.evaluate_iter(mode='test')
                self.model.load_state_dict(sd)
            self.wa_preds[('swa', e)] = np.asarray(swa_preds)
            self.wa_rows.append(dict(epoch=e, dev=100 * dev_macro_f1, test=100 * test_macro_f1,
                                     swa_dev=100 * swa_dev, swa_test=100 * swa_test))
            print(f"Epoch {e}/{run_epochs} | Train Loss {train_loss:.4f} | Val Loss {dev_loss:.4f} | "
                  f"Dev F1 {100 * dev_macro_f1:.2f} | Test F1 {100 * test_macro_f1:.2f} || "
                  f"SWA(1..{e}) Dev {100 * swa_dev:.2f} | Test {100 * swa_test:.2f}   (test chỉ để vẽ đường cong)")
        self.final_sd = sd
        print("\n Hoàn thành huấn luyện!")