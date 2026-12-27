import os
import sys
import queue
import random
import numpy as np
import threading
from tkinter import *
from tkinter import ttk, messagebox, filedialog
from sklearn.metrics import accuracy_score

# ─── مسیر پروژه ──────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

def _find_default_csv():
    for p in (os.path.join(BASE_DIR, "data", "heart.csv"), os.path.join(BASE_DIR, "heart.csv")):
        if os.path.exists(p):
            return p
    return os.path.join(BASE_DIR, "data", "heart.csv")     # missing -> file dialog is shown

DEFAULT_CSV = _find_default_csv()

from data_loader import load_data, load_frame
from xcs         import XCS, REWARD
from utils       import decode_rule, format_metrics
import evaluate as ev

# ─── رنگ‌ها ──────────────────────────────────────────────────────────────────
BG      = "#F4F1EC"
GREEN   = "#A8D5A2"
YELLOW  = "#FAE07E"
BLUE    = "#A8C8E8"
PINK    = "#F4A8A8"
DARK    = "#2C3E50"
GRAY    = "#D5D5D5"

# ─── وضعیت سراسری ────────────────────────────────────────────────────────────
X_train = X_test = y_train = y_test = None
feature_names = scaler = xcs = None
current_path = None
is_trained = False

EPOCHS         = 70    # تعداد epoch های آموزش
POP_SIZE       = 300   # اندازه جمعیت
SEED           = 42    # for reproducible training runs

# Messages from the training thread to the GUI thread. Tkinter is NOT thread-safe, so the
# worker never touches a widget; it posts callables here and the GUI thread runs them.
ui_queue = queue.Queue()


# ─── بارگذاری dataset ─────────────────────────────────────────────────────────
def load_dataset(path=None):
    global X_train, X_test, y_train, y_test, feature_names, scaler, xcs, is_trained, current_path

    if path is None:
        path = DEFAULT_CSV

    if not os.path.exists(path):
        path = filedialog.askopenfilename(
            title="انتخاب heart.csv",
            filetypes=[("Dataset", "*.csv *.xlsx *.xls"), ("CSV", "*.csv"), ("Excel", "*.xlsx *.xls")]
        )
        if not path:
            messagebox.showerror("Error", "فایل انتخاب نشد!")
            return False

    try:
        X_train, X_test, y_train, y_test, feature_names, scaler = load_data(
            path, verbose=True
        )
        xcs          = XCS(num_features=len(feature_names), population_size=POP_SIZE)
        is_trained   = False
        current_path = path
        status_var.set(
            f"✅ Loaded: {os.path.basename(path)}  "
            f"| Unique patients: Train={len(X_train)}  Test={len(X_test)}\n"
            f"   Detected: {scaler.profile.summary()}"
        )
        return True
    except Exception as e:
        messagebox.showerror("Load Error", str(e))
        return False


# ─── آموزش ───────────────────────────────────────────────────────────────────
def train_model():
    global is_trained

    if xcs is None:
        messagebox.showwarning("!", "ابتدا dataset را بارگذاری کنید.")
        return

    for b in (train_btn, eval_btn, cv_btn):
        b.config(state=DISABLED)
    output_box.delete("1.0", END)

    def _train():
        global is_trained
        try:
            random.seed(SEED); np.random.seed(SEED)
            xcs.reset()                                   # every press = a fresh model
            log("═" * 55)
            log(f"  آموزش XCS — {EPOCHS} epoch  |  جمعیت={POP_SIZE}")
            log("═" * 55)

            for epoch in range(EPOCHS):
                idx = np.random.permutation(len(X_train))
                for i in idx:
                    xcs.train_on_sample(X_train[i], y_train[i])

                # Only TRAINING accuracy is monitored here. The test set is not touched until
                # training is finished, so it cannot influence any decision.
                if (epoch + 1) % 5 == 0 or epoch == 0:
                    tr_acc = xcs.evaluate(X_train, y_train)
                    bar = "█" * int(tr_acc * 20) + "░" * (20 - int(tr_acc * 20))
                    log(
                        f"Epoch {epoch+1:>3}/{EPOCHS}  "
                        f"Train={tr_acc*100:5.1f}%  "
                        f"|{bar}|  Rules={len(xcs.population)} (micro={xcs.micro_size()})"
                    )

            is_trained = True
            te_acc = xcs.evaluate(X_test, y_test)         # evaluated ONCE, on the final model
            log("\n" + "═" * 55)
            log(f"  ✅ آموزش تمام شد!  Final Test Accuracy: {te_acc*100:.2f}%")
            log("     (final model, held-out unique patients; use Evaluate for full metrics)")
            log("═" * 55)
        except Exception as e:                            # never leave the buttons disabled
            log(f"❌ Training error: {e}")
        finally:
            ui_queue.put(lambda: [b.config(state=NORMAL) for b in (train_btn, eval_btn, cv_btn)])

    # اجرای آموزش در thread جداگانه تا UI freeze نشود
    t = threading.Thread(target=_train, daemon=True)
    t.start()


# ─── ارزیابی ─────────────────────────────────────────────────────────────────
def evaluate_model():
    if xcs is None:
        messagebox.showwarning("!", "ابتدا dataset را بارگذاری کنید.")
        return
    if not is_trained:
        if not messagebox.askyesno("!", "مدل هنوز آموزش ندیده. ادامه می‌دهید؟"):
            return

    output_box.delete("1.0", END)
    log("📊 در حال ارزیابی...")

    xcs_preds = [xcs.predict(s) for s in X_test]

    log("═" * 55)
    log(format_metrics(y_test, xcs_preds, title="XCS — held-out test set"))
    log("═" * 55)

    # Reference points only: they are NOT part of the XCS model, they just show what a
    # trivial predictor and two standard classifiers reach on the same split.
    majority = int(np.mean(y_train) >= 0.5)
    maj_acc  = accuracy_score(y_test, [majority] * len(y_test))

    from sklearn.tree import DecisionTreeClassifier
    dt = DecisionTreeClassifier(random_state=42, max_depth=6)
    dt.fit(X_train, y_train)
    dt_acc = accuracy_score(y_test, dt.predict(X_test))

    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))

    log("\n[Reference baselines on the same split — not used by XCS]")
    log(f"  Always predict majority class : {maj_acc*100:.2f}%")
    log(f"  Decision Tree                 : {dt_acc*100:.2f}%")
    log(f"  Random Forest                 : {rf_acc*100:.2f}%")
    log(f"\n  (n_test = {len(y_test)} patients: one accuracy figure is accurate only to about ±{np.sqrt(.8*.2/len(y_test))*100:.0f} points,")
    log("   and XCS is stochastic: re-training can move it by a few more. Press 📈 CV for a")
    log("   more reliable estimate over all patients.)")


# ─── اعتبارسنجی متقاطع (تخمین قابل‌اعتمادتر از یک تقسیم train/test) ───────────────
def cv_model():
    """5-fold x 2 stratified CV of a fresh XCS on ALL unique patients of the loaded file."""
    if current_path is None:
        messagebox.showwarning("!", "ابتدا dataset را بارگذاری کنید.")
        return

    for b in (train_btn, eval_btn, cv_btn):
        b.config(state=DISABLED)
    output_box.delete("1.0", END)

    def _cv():
        try:
            X, y, profile = load_frame(current_path)
            log("═" * 55)
            log(f"  Cross-validation 5-fold x 2  |  {len(y)} unique patients")
            log("  (a fresh model per fold; the model trained above is not used)")
            log("═" * 55)
            rows, cms = ev.cross_validate_xcs(
                X, y, profile,
                progress=lambda k, n, acc: log(f"  fold {k+1:>2}/{n}: accuracy = {acc*100:5.1f}%"))
            s = ev.summarize(rows)
            log("\n" + "═" * 55)
            log(f"  Accuracy   : {s['accuracy'][0]*100:5.1f}% ± {s['accuracy'][1]*100:.1f}")
            log(f"  Precision  : {s['precision'][0]*100:5.1f}% ± {s['precision'][1]*100:.1f}   (disease)")
            log(f"  Recall     : {s['recall'][0]*100:5.1f}% ± {s['recall'][1]*100:.1f}")
            log(f"  F1-score   : {s['f1'][0]*100:5.1f}% ± {s['f1'][1]*100:.1f}")
            log(f"\n  Confusion matrix (sum of all test folds)   predicted")
            log(f"                         Healthy   Disease")
            log(f"  true Healthy         {cms[0,0]:8d}  {cms[0,1]:8d}")
            log(f"  true Heart Disease   {cms[1,0]:8d}  {cms[1,1]:8d}")
            log("═" * 55)
            log("  ± = standard deviation across folds; single folds vary by several points.")
        except Exception as e:
            log(f"❌ CV error: {e}")
        finally:
            ui_queue.put(lambda: [b.config(state=NORMAL) for b in (train_btn, eval_btn, cv_btn)])

    threading.Thread(target=_cv, daemon=True).start()


# ─── نمایش قوانین ────────────────────────────────────────────────────────────
RULES_PER_CLASS = 8

def show_rules():
    if xcs is None or not xcs.population:
        messagebox.showwarning("!", "ابتدا مدل را آموزش دهید.")
        return

    output_box.delete("1.0", END)
    # XCS keeps a COMPLETE action map: next to rules that are right in their region it also
    # holds very accurate rules whose payoff is ~0 ("this class is WRONG here"). They are
    # useful for prediction but misleading to read as "IF ... THEN class", so only rules
    # that are right more often than wrong (payoff >= REWARD/2) are listed.
    good = [r for r in xcs.population if r.prediction >= REWARD / 2]
    matured = [r for r in good if r.experience >= 10] or good
    if not matured:
        messagebox.showwarning("!", "هنوز قانون قابل‌نمایشی وجود ندارد.")
        return

    log(f"⭐ TOP قوانین برتر XCS (هر کلاس {RULES_PER_CLASS} قانون، بر اساس fitness)\n")
    for cls, title in ((1, "🔴 HEART DISEASE rules"), (0, "🟢 HEALTHY rules")):
        top = sorted((r for r in matured if r.action == cls),
                     key=lambda r: r.fitness, reverse=True)[:RULES_PER_CLASS]   # never sort the population itself
        log(f"━━━ {title} ━━━")
        for i, r in enumerate(top, 1):
            log(f"[#{i}]  {decode_rule(r, feature_names, scaler)}")
        log("")


# ─── پنجره پیش‌بینی بیمار جدید ──────────────────────────────────────────────
def open_predict_window():
    if xcs is None:
        messagebox.showwarning("!", "ابتدا dataset را بارگذاری کنید.")
        return
    if not is_trained:
        if not messagebox.askyesno("!", "مدل هنوز آموزش ندیده. ادامه می‌دهید؟"):
            return

    win = Toplevel(root)
    win.title("پیش‌بینی بیمار جدید")
    win.geometry("440x640")
    win.configure(bg=BLUE)
    win.resizable(False, False)

    Label(win, text="اطلاعات بیمار را وارد کنید",
          bg=BLUE, font=("Arial", 13, "bold"), fg=DARK).pack(pady=10)

    # Meaning of the codes of the LOADED dataset (scaler.profile.categories)
    def _codes(name):
        cats = scaler.categories.get(name, {})
        return "  ".join(f"{c}={lbl}" for c, lbl in cats.items()) or "(کد عددی)"

    hints = {
        'age':      'سن (مثال: 55)',
        'sex':      f'جنسیت: {_codes("sex")}',
        'cp':       f'نوع درد: {_codes("cp")}',
        'trestbps': 'فشار خون استراحت (مثال: 130)',
        'chol':     'کلسترول سرم (مثال: 250)',
        'fbs':      'قند خون ناشتا > 120؟  1=بله  0=خیر',
        'restecg':  f'ECG استراحت: {_codes("restecg")}',
        'thalach':  'حداکثر ضربان قلب (مثال: 150)',
        'exang':    'آنژین ورزشی: 1=بله  0=خیر',
        'oldpeak':  'ST depression (مثال: 1.5)',
        'slope':    f'شیب ST: {_codes("slope")}',
        'ca':       'تعداد رگ‌های اصلی (0–3)',
        'thal':     f'تالاسمی: {_codes("thal")}',
    }

    scroll_frame = Frame(win, bg=BLUE)
    scroll_frame.pack(fill=BOTH, expand=True, padx=10, pady=5)

    entries = []
    for name in feature_names:
        row = Frame(scroll_frame, bg=BLUE)
        row.pack(fill=X, pady=2)
        hint = hints.get(name, name)
        Label(row, text=hint, bg=BLUE, anchor='w',
              font=("Arial", 8), width=40, wraplength=280,
              justify=LEFT).pack(side=LEFT)
        e = Entry(row, width=8, font=("Arial", 10))
        e.pack(side=LEFT, padx=4)
        entries.append(e)

    # Two real rows of the loaded dataset (see data_loader), picked by clinical profile.
    # Their codes depend on the dataset, so they come from its profile; unknown datasets have none.
    examples = scaler.profile.examples

    def _prefill(vals):
        for e, v in zip(entries, vals):
            e.delete(0, END); e.insert(0, str(v))

    btn_row = Frame(win, bg=BLUE)
    btn_row.pack()
    if examples:
        Button(btn_row, text="نمونه سالم", bg=GREEN, font=("Arial", 9),
               command=lambda: _prefill(examples['healthy'])).pack(side=LEFT, padx=5)
        Button(btn_row, text="نمونه بیمار", bg=PINK, font=("Arial", 9),
               command=lambda: _prefill(examples['sick'])).pack(side=LEFT, padx=5)

    def submit():
        try:
            vals = []
            for e in entries:
                v = e.get().strip()
                if v == "":
                    raise ValueError("مقدار خالی")
                vals.append(float(v))
        except ValueError:
            messagebox.showerror("خطا", "همه فیلدها را با عدد پر کنید.")
            return

        # same preprocessing object as used for the training data
        scaled = scaler.transform([vals])[0]
        pred, pa, n_match = xcs.prediction_details(scaled)

        # payoff 0-1000 is ~ 1000 x P(class); show it as a rough support percentage
        support = " | ".join(
            f"{CLASS_LABELS[a]}: {pa[a]/10:.0f}%" for a in sorted(pa)
        ) or "—"

        if pred == 1:
            msg = (f"🔴 بیماری قلبی تشخیص داده شد\n\n"
                   f"{n_match} قانون تطبیق یافت\nPayoff → {support}")
            messagebox.showwarning("نتیجه پیش‌بینی", msg)
        else:
            msg = (f"🟢 بیمار سالم است\n\n"
                   f"{n_match} قانون تطبیق یافت\nPayoff → {support}")
            messagebox.showinfo("نتیجه پیش‌بینی", msg)

    Button(win, text="🔍  پیش‌بینی", bg=YELLOW, font=("Arial", 12, "bold"),
           width=22, command=submit).pack(pady=10)


# ─── ابزارها ─────────────────────────────────────────────────────────────────
CLASS_LABELS = {0: "Healthy", 1: "Disease"}

def log(text):
    """Append to the output box. Safe to call from any thread."""
    def _append():
        output_box.insert(END, str(text) + "\n")
        output_box.see(END)
    if threading.current_thread() is threading.main_thread():
        _append()
    else:
        ui_queue.put(_append)

def _pump_ui_queue():
    """Runs, on the GUI thread, whatever the worker thread has queued."""
    try:
        while True:
            ui_queue.get_nowait()()
    except queue.Empty:
        pass
    root.after(50, _pump_ui_queue)

def browse_file():
    path = filedialog.askopenfilename(
        title="انتخاب dataset",
        filetypes=[("Dataset", "*.csv *.xlsx *.xls"), ("CSV", "*.csv"), ("Excel", "*.xlsx *.xls")]
    )
    if path:
        load_dataset(path)

def clear_output():
    output_box.delete("1.0", END)


# ─── UI ──────────────────────────────────────────────────────────────────────
root = Tk()
root.title("XCS — Heart Disease Classifier")
root.geometry("1000x700")
root.configure(bg=BG)
root.resizable(True, True)

# ─── Header ──────────────────────────────────────────────────────────────────
hdr = Frame(root, bg=DARK, pady=8)
hdr.pack(fill=X)
Label(hdr, text="🫀  XCS Heart Disease Classifier",
      bg=DARK, fg="white", font=("Arial", 14, "bold")).pack()

# ─── Status bar ──────────────────────────────────────────────────────────────
status_var = StringVar(value="⏳ در حال بارگذاری dataset...")
Label(root, textvariable=status_var, bg=BG,
      font=("Arial", 9), fg="#555").pack(anchor=W, padx=12, pady=3)

# ─── Output box ──────────────────────────────────────────────────────────────
out_frame = Frame(root, bg=BG)
out_frame.pack(fill=BOTH, expand=True, padx=12, pady=(0, 5))

sb = Scrollbar(out_frame)
sb.pack(side=RIGHT, fill=Y)

output_box = Text(out_frame, font=("Consolas", 10), wrap=WORD,
                  yscrollcommand=sb.set, bg="#FDFDFB", relief=FLAT,
                  borderwidth=1)
output_box.pack(fill=BOTH, expand=True)
sb.config(command=output_box.yview)

# ─── دکمه‌ها ──────────────────────────────────────────────────────────────────
btn_frame = Frame(root, bg=BG)
btn_frame.pack(pady=8)

train_btn = Button(btn_frame, text=f"🧠  Train ({EPOCHS} epoch)",
                   bg=GREEN,  width=16, font=("Arial", 11), command=train_model)
eval_btn  = Button(btn_frame, text="📊  Evaluate",
                   bg=YELLOW, width=12, font=("Arial", 11), command=evaluate_model)
cv_btn    = Button(btn_frame, text="📈  CV (5×2)",
                   bg=GREEN,  width=11, font=("Arial", 11), command=cv_model)
rule_btn  = Button(btn_frame, text="📋  Rules",
                   bg=PINK,   width=10, font=("Arial", 11), command=show_rules)
pred_btn  = Button(btn_frame, text="🔍  Predict",
                   bg=BLUE,   width=10, font=("Arial", 11), command=open_predict_window)
file_btn  = Button(btn_frame, text="📂  Load CSV",
                   bg=GRAY,   width=11, font=("Arial", 11), command=browse_file)
clr_btn   = Button(btn_frame, text="🗑  Clear",
                   bg=GRAY,   width=8,  font=("Arial", 11), command=clear_output)

for col, b in enumerate((train_btn, eval_btn, cv_btn, rule_btn, pred_btn, file_btn, clr_btn)):
    b.grid(row=0, column=col, padx=4)

# ─── بارگذاری خودکار ─────────────────────────────────────────────────────────
root.after(50, _pump_ui_queue)
root.after(200, lambda: load_dataset(DEFAULT_CSV))

if __name__ == "__main__":
    root.mainloop()
