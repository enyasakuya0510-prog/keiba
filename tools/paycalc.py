"""「いくら賭けると、当たったらいくらになるか」の入力欄と表示。有馬記念ページとG1ページで共通。
各カードの <p class="pay" data-k="キー"> に、PAY[キー](keiba.bets.payout_outcomes の結果)から金額を出す。"""

HTML = """<div class="calc"><label for="stake">1点に賭ける金額</label>
<div class="row"><input id="stake" type="number" min="100" step="100" value="1000" inputmode="numeric"><span>円</span>
<button type="button" data-v="100">100円</button><button type="button" data-v="1000">1,000円</button><button type="button" data-v="10000">1万円</button></div>
<p class="note">各券種の本命1点にこの金額を賭けたら、当たったときにいくら戻るかを表示します。「平均」は確率をかけた期待値です。「目安」はオッズ発売前の見込み(JRAの払戻率÷確率)で、その間は平均が払戻率(75〜80%)と同じになります。発売後は実際のオッズで計算します。</p></div>
"""

CSS = """.calc .note{font-size:14px;color:var(--mute)}
.calc{border:1.5px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:14px}
.calc label{font-weight:700;display:block;margin-bottom:6px}
.calc .row{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.calc input{font:inherit;font-size:20px;width:5.5em;min-height:44px;padding:4px 10px;border:1.5px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink)}
.calc button{font:inherit;min-height:44px;padding:0 10px;border:1.5px solid var(--turf);border-radius:8px;background:var(--bg);color:var(--ink);cursor:pointer}
.calc .note{margin:8px 0 0}
.pay{margin:8px 0 0;font-size:15px;line-height:1.5}.pay b{font-size:18px}
.card.lead .pay{color:#fff}.avg{font-size:13px;color:var(--mute)}.card.lead .avg{color:#d9ecdf}
.est{font-size:12px;border:1px solid currentColor;border-radius:4px;padding:0 4px;opacity:.8}"""

_JS = """<script>
const PAY = __PAY__;
const yen = v => Math.floor(v / 10) * 10;
const fmt = v => yen(v).toLocaleString("ja-JP") + "円";
function update() {
  const inp = document.getElementById("stake");
  let s = Math.max(100, Math.round((+inp.value || 0) / 100) * 100);
  document.querySelectorAll(".pay").forEach(el => {
    const o = PAY[el.dataset.k];
    if (!o) return;
    let avg = 0, parts = [];
    for (const [label, p, m] of o.list) {
      avg += p * s * m;
      parts.push((o.list.length > 1 ? label + "なら " : "当たれば ") + "<b>" + fmt(s * m) + "</b>");
    }
    el.innerHTML = fmt(s) + " → " + parts.join(" / ") + (o.src === "目安" ? ' <span class="est">目安</span>' : "")
      + '<br><span class="avg">平均 ' + fmt(avg) + "(賭け金の" + Math.round(avg / s * 100) + "%)</span>";
  });
}
document.getElementById("stake").addEventListener("input", update);
document.querySelectorAll(".calc button").forEach(b => b.addEventListener("click", () => {
  document.getElementById("stake").value = b.dataset.v; update();
}));
update();
</script>
"""


def js(pay_json):
    """pay_json: {キー: payout_outcomes の結果} または リスト の JSON 文字列"""
    return _JS.replace("__PAY__", pay_json)
