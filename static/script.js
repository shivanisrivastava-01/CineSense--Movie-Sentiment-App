const $ = (id) => document.getElementById(id);

const reviewEl = $("review");
const predictBtn = $("predictBtn");
const errorEl = $("error");

const SAMPLES = {
  pos: "This film is an absolute masterpiece. The acting is superb, the story is beautifully told and the soundtrack gave me chills. One of the best movies I have seen in years — I would happily watch it again.",
  neg: "What a waste of two hours. The plot made no sense, the dialogue was painfully bad and the acting was wooden. I was bored from start to finish and honestly regret paying for the ticket. Avoid it.",
  mixed: "The visuals were stunning and the first half kept me interested, but the ending was rushed and the characters never really developed. Some great moments, yet overall it felt forgettable.",
  sarcasm: "Oh great, another superhero movie with a villain who wants to destroy the world. Wow, so original. I just loved sitting through a two and a half hour toy commercial.",
};

let history = [];

// ---------- helpers ----------
function updateWordCount() {
  const n = reviewEl.value.trim() ? reviewEl.value.trim().split(/\s+/).length : 0;
  $("wordCount").textContent = `${n} word${n === 1 ? "" : "s"}`;
}

function setLoading(on) {
  predictBtn.disabled = on;
  predictBtn.classList.toggle("loading", on);
  predictBtn.querySelector(".btn-label").textContent = on ? "Analyzing..." : "Analyze sentiment";
}

function fillWords(listId, words) {
  const ul = $(listId);
  ul.innerHTML = "";
  if (!words.length) {
    ul.innerHTML = '<li class="none">—</li>';
    return;
  }
  words.forEach(({ word }) => {
    const li = document.createElement("li");
    li.textContent = word;
    ul.appendChild(li);
  });
}

function animateNumber(el, target) {
  const start = performance.now();
  const step = (t) => {
    const p = Math.min((t - start) / 700, 1);
    el.textContent = `${(target * (1 - Math.pow(1 - p, 3))).toFixed(1)}%`;
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ---------- render ----------
function showResult(data) {
  $("emptyState").hidden = true;
  const result = $("result");
  result.hidden = false;
  result.style.animation = "none"; void result.offsetWidth; result.style.animation = "";

  const isPos = data.sentiment === "positive";
  $("ticket").className = `ticket ${data.sentiment}`;
  $("verdict").textContent = isPos ? "Positive" : "Negative";
  $("emoji").textContent = isPos ? "🍿" : "🍅";
  animateNumber($("confidence"), data.confidence);

  $("needle").style.left = "50%";
  requestAnimationFrame(() => { $("needle").style.left = `${data.positive_probability}%`; });
  $("probText").textContent = `P(positive) = ${data.positive_probability}%`;

  fillWords("posWords", data.positive_words);
  fillWords("negWords", data.negative_words);
  $("cleanedText").textContent = data.cleaned_text;
}

function renderHistory() {
  const ul = $("history");
  ul.innerHTML = "";
  if (!history.length) {
    ul.innerHTML = '<li class="history-empty">Nothing yet.</li>';
    return;
  }
  history.forEach((item) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="tag ${item.data.sentiment}">${item.data.sentiment.toUpperCase()}</span>
                    <span class="text"></span>
                    <span class="pct">${item.data.confidence}%</span>`;
    li.querySelector(".text").textContent = item.review;
    li.title = "Click to load this review again";
    li.onclick = () => { reviewEl.value = item.review; updateWordCount(); showResult(item.data); };
    ul.appendChild(li);
  });
}

// ---------- API call ----------
async function analyze() {
  const review = reviewEl.value.trim();
  errorEl.textContent = "";
  if (!review) {
    errorEl.textContent = "Write or paste a review first.";
    reviewEl.focus();
    return;
  }
  setLoading(true);
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong.");
    showResult(data);
    history.unshift({ review, data });
    history = history.slice(0, 8);
    renderHistory();
  } catch (err) {
    errorEl.textContent = err.message === "Failed to fetch"
      ? "Can't reach the server. Is app.py running?"
      : err.message;
  } finally {
    setLoading(false);
  }
}

// ---------- events ----------
predictBtn.addEventListener("click", analyze);
reviewEl.addEventListener("input", updateWordCount);
reviewEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyze();
});
$("clearBtn").addEventListener("click", () => {
  reviewEl.value = "";
  errorEl.textContent = "";
  updateWordCount();
  reviewEl.focus();
});
$("clearHistory").addEventListener("click", () => { history = []; renderHistory(); });
document.querySelectorAll(".chip").forEach((chip) =>
  chip.addEventListener("click", () => {
    reviewEl.value = SAMPLES[chip.dataset.sample];
    updateWordCount();
    analyze();
  })
);
