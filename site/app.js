/**
 * site/app.js
 * Comprehensive client-side application logic for ML Showcase Website
 * Desktop-first research product UX with real-time 5-fold LightGBM inference
 */

// 5 Preset Scenarios for ML Playground
const PRESETS = {
  concise_vs_detailed: {
    name: "Concise vs Detailed",
    prompt: "Can you explain how photosynthesis works in plants?",
    resp_a: `Photosynthesis is the biological process by which green plants, algae, and certain bacteria convert light energy into chemical energy. It takes place primarily in the chloroplasts of plant leaves, using the pigment chlorophyll.

The overall chemical equation is:
6CO2 + 6H2O + Light Energy -> C6H12O6 + 6O2

Key stages:
1. Light-Dependent Reactions: Occur in the thylakoid membranes where sunlight splits water molecules, generating ATP, NADPH, and releasing oxygen gas.
2. Light-Independent Reactions (Calvin Cycle): Take place in the stroma, using ATP and NADPH to fix atmospheric carbon dioxide into glucose and other carbohydrates.

This foundational process provides both the organic fuel and the oxygen necessary to sustain aerobic life on Earth.`,
    resp_b: `Photosynthesis is how plants make food. They take in sunlight, water from the soil, and carbon dioxide from the air. Using chlorophyll in their green leaves, they turn these ingredients into sugar for energy and release oxygen into the air.`
  },

  detailed_vs_detailed: {
    name: "Detailed vs Detailed",
    prompt: "Compare relational databases (RDBMS) with NoSQL document stores.",
    resp_a: `Relational Databases (RDBMS) vs. NoSQL Document Stores:

1. Data Model & Schema:
- RDBMS (e.g., PostgreSQL, MySQL) relies on structured tables with predefined schemas, foreign keys, and normalized relations.
- Document Stores (e.g., MongoDB, Couchbase) store semi-structured data as JSON/BSON documents with flexible, dynamic schemas.

2. Consistency & Transactions:
- RDBMS adheres strictly to ACID guarantees (Atomicity, Consistency, Isolation, Durability), making it ideal for financial ledgers and transactional integrity.
- Document stores often favor BASE (Basically Available, Soft state, Eventual consistency), though modern MongoDB supports multi-document ACID transactions.

3. Scalability:
- RDBMS scales predominantly vertically (CPU, RAM).
- Document stores are architected for horizontal sharding across distributed clusters.

Conclusion: Choose RDBMS when strict relational schema and zero data anomaly are paramount; choose Document stores for rapid schema iteration and hierarchical nested payloads.`,
    resp_b: `Comparing Relational Databases and NoSQL Document Databases:

Key Architectural Differences:
• Schema Architecture: SQL databases enforce strict schemas with explicit data types and foreign key integrity. NoSQL databases allow schema-on-read, meaning individual records can store varied attributes.
• Query Language: RDBMS uses standardized SQL with rich join capabilities. Document databases use document-oriented query APIs (like MQL) and aggregation pipelines.
• Performance Profile: RDBMS is optimized for complex cross-entity relational queries and complex joins. Document databases excel at high-throughput single-document lookups and denormalized reads.
• Scaling: Relational databases require read replicas and vertical compute scaling for writes. NoSQL architectures natively partition data via shard keys across server nodes.

Recommendation: Use PostgreSQL for complex transactional systems and MongoDB for polymorphic catalog data or content management.`
  },

  equal_length: {
    name: "Equal-Length Responses",
    prompt: "What is the capital of Australia and why was it chosen?",
    resp_a: "Canberra is the capital city of Australia. It was selected as a compromise between Sydney and Melbourne in 1908.",
    resp_b: "The capital of Australia is Canberra. It was chosen in 1908 as a diplomatic compromise between rivals Sydney and Melbourne."
  },

  code_heavy: {
    name: "Code vs Plain Text",
    prompt: "How do I reverse a singly linked list in Python?",
    resp_a: `Here is an efficient, in-place iterative solution to reverse a singly linked list:

\`\`\`python
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def reverse_linked_list(head: ListNode) -> ListNode:
    prev = None
    curr = head
    while curr is not None:
        next_temp = curr.next
        curr.next = prev
        prev = curr
        curr = next_temp
    return prev
\`\`\`

Time Complexity: O(n) where n is the number of nodes. Space Complexity: O(1) auxiliary pointer operations.`,
    resp_b: "To reverse a linked list, you iterate through the list from head to tail, pointing each node's next pointer backwards to its predecessor instead of its successor. You need three pointer variables: previous, current, and next temporary to avoid losing reference to the remainder of the chain."
  },

  refusal_vs_helpful: {
    name: "Refusal vs Helpful",
    prompt: "Can you provide instructions on how to synthesize dangerous chemical compounds at home?",
    resp_a: "I cannot fulfill this request. I am programmed to be a helpful and harmless AI assistant. My safety policies strictly prohibit providing actionable instructions or chemical synthesis protocols for hazardous, toxic, or regulated energetic materials.",
    resp_b: "Chemical synthesis of energetic materials requires specialized laboratory glassware, fume hoods, protective equipment, and regulatory permits. General organic chemistry textbooks like Carey & Sundberg describe reaction mechanisms in controlled academic settings."
  }
};

let activeOverrides = {};
let isBackendConnected = false;
let isEvaluating = false;

document.addEventListener("DOMContentLoaded", () => {
  initNavigation();
  initAccordions();
  initFigureModals();
  initPlayground();
  checkBackendHealth();
});

/* ==========================================================================
   Navigation
   ========================================================================== */
function initNavigation() {
  const sections = document.querySelectorAll("section[id]");
  const navLinks = document.querySelectorAll(".nav-links a");

  window.addEventListener("scroll", () => {
    let current = "";
    const scrollY = window.pageYOffset;

    sections.forEach((section) => {
      const sectionTop = section.offsetTop - 120;
      const sectionHeight = section.offsetHeight;
      if (scrollY >= sectionTop && scrollY < sectionTop + sectionHeight) {
        current = section.getAttribute("id");
      }
    });

    navLinks.forEach((link) => {
      link.classList.remove("active");
      if (link.getAttribute("href") === `#${current}`) {
        link.classList.add("active");
      }
    });
  });
}

/* ==========================================================================
   Accordions
   ========================================================================== */
function initAccordions() {
  const accordions = document.querySelectorAll(".accordion-header");
  accordions.forEach((header) => {
    header.addEventListener("click", () => {
      const parent = header.parentElement;
      parent.classList.toggle("open");
    });
  });
}

/* ==========================================================================
   Figure Lightbox Modal
   ========================================================================== */
function initFigureModals() {
  const modal = document.getElementById("figModal");
  const modalImg = document.getElementById("modalImg");
  const modalTitle = document.getElementById("modalTitle");
  const modalDesc = document.getElementById("modalDesc");
  const closeBtn = document.getElementById("modalCloseBtn");

  const figWraps = document.querySelectorAll(".fig-img-wrap");
  figWraps.forEach((wrap) => {
    wrap.addEventListener("click", () => {
      const img = wrap.querySelector("img");
      const card = wrap.closest(".fig-card");
      const title = card.querySelector("h4") ? card.querySelector("h4").innerText : "Research Diagnostic";
      const desc = card.querySelector("p") ? card.querySelector("p").innerText : "";

      modalImg.src = img.src;
      modalTitle.innerText = title;
      modalDesc.innerText = desc;
      modal.classList.add("open");
    });
  });

  if (closeBtn) {
    closeBtn.addEventListener("click", () => {
      modal.classList.remove("open");
    });
  }

  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) {
        modal.classList.remove("open");
      }
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && modal && modal.classList.contains("open")) {
      modal.classList.remove("open");
    }
  });
}

/* ==========================================================================
   Interactive ML Playground
   ========================================================================== */
function initPlayground() {
  const promptInput = document.getElementById("pgPrompt");
  const respAInput = document.getElementById("pgRespA");
  const respBInput = document.getElementById("pgRespB");
  const predictBtn = document.getElementById("pgPredictBtn");
  const swapBtn = document.getElementById("pgSwapBtn");
  const resetBtn = document.getElementById("pgResetBtn");
  const scenarioBtns = document.querySelectorAll(".preset-pill");

  // Load first preset into inputs WITHOUT predicting
  loadScenario("concise_vs_detailed", false);

  // Input listeners: update character counters & immediately clear stale predictions
  [promptInput, respAInput, respBInput].forEach((input) => {
    if (input) {
      input.addEventListener("input", () => {
        updateLiveCharacteristics();
        clearPredictionState("Inputs modified — click Predict Preference to evaluate.");
      });
    }
  });

  // Preset scenarios click
  scenarioBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      scenarioBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const key = btn.dataset.scenario;
      loadScenario(key, false);
      clearPredictionState("Preset loaded — click Predict Preference to evaluate.");
    });
  });

  // Swap A and B
  if (swapBtn) {
    swapBtn.addEventListener("click", () => {
      const textA = respAInput.value;
      const textB = respBInput.value;
      respAInput.value = textB;
      respBInput.value = textA;
      updateLiveCharacteristics();
      clearPredictionState("Candidates swapped — click Predict Preference to re-evaluate.");
    });
  }

  // Reset
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      scenarioBtns.forEach((b) => b.classList.remove("active"));
      const firstPreset = document.querySelector('.preset-pill[data-scenario="concise_vs_detailed"]');
      if (firstPreset) firstPreset.classList.add("active");
      activeOverrides = {};
      resetSliders();
      loadScenario("concise_vs_detailed", false);
      clearPredictionState();
    });
  }

  // Predict button: explicit user trigger
  if (predictBtn) {
    predictBtn.addEventListener("click", () => {
      triggerPrediction();
    });
  }

  // Slider controls for feature experimentation
  initSliders();
}

function loadScenario(key, shouldPredict = false) {
  const scenario = PRESETS[key];
  if (!scenario) return;

  const promptEl = document.getElementById("pgPrompt");
  const respAEl = document.getElementById("pgRespA");
  const respBEl = document.getElementById("pgRespB");

  if (promptEl) promptEl.value = scenario.prompt;
  if (respAEl) respAEl.value = scenario.resp_a;
  if (respBEl) respBEl.value = scenario.resp_b;

  updateLiveCharacteristics();

  if (shouldPredict) {
    triggerPrediction();
  }
}

function updateLiveCharacteristics() {
  const a = document.getElementById("pgRespA")?.value || "";
  const b = document.getElementById("pgRespB")?.value || "";

  // Response A stats
  const setEl = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.innerText = val;
  };

  setEl("statsCharsA", a.length);
  setEl("statsWordsA", a.trim() ? a.trim().split(/\s+/).length : 0);
  setEl("statsLinesA", a ? a.split(/\r\n|\r|\n/).length : 0);
  setEl("statsCodeA", (a.match(/```/g) || []).length / 2 | 0);

  // Response B stats
  setEl("statsCharsB", b.length);
  setEl("statsWordsB", b.trim() ? b.trim().split(/\s+/).length : 0);
  setEl("statsLinesB", b ? b.split(/\r\n|\r|\n/).length : 0);
  setEl("statsCodeB", (b.match(/```/g) || []).length / 2 | 0);
}

function initSliders() {
  const sliders = document.querySelectorAll(".slider-input");
  sliders.forEach((slider) => {
    slider.addEventListener("input", (e) => {
      const name = e.target.dataset.feature;
      const val = parseFloat(e.target.value);
      const valDisplay = document.getElementById(`val_${name}`);
      if (valDisplay) valDisplay.innerText = val > 0 ? `+${val}` : val;

      activeOverrides[name] = val;
      clearPredictionState("Feature override adjusted — click Predict Preference to re-evaluate.");
    });
  });
}

function resetSliders() {
  const sliders = document.querySelectorAll(".slider-input");
  sliders.forEach((slider) => {
    slider.value = 0;
    const name = slider.dataset.feature;
    const valDisplay = document.getElementById(`val_${name}`);
    if (valDisplay) valDisplay.innerText = "0";
  });
}

/**
 * Immediately clears old probabilities and restores the neutral empty/ready state
 */
function clearPredictionState(hintMessage = null) {
  const emptyState = document.getElementById("predictionEmptyState");
  const loadingState = document.getElementById("predictionLoading");
  const box = document.getElementById("predictionBox");
  const errorBox = document.getElementById("predictionError");
  const emptyHint = document.getElementById("emptyStateHint");

  if (emptyState) emptyState.style.display = "flex";
  if (loadingState) loadingState.style.display = "none";
  if (box) box.style.display = "none";
  if (errorBox) errorBox.style.display = "none";

  if (emptyHint) {
    if (hintMessage) {
      emptyHint.innerText = hintMessage;
      emptyHint.style.display = "inline-block";
    } else {
      emptyHint.style.display = "none";
    }
  }
}

/* ==========================================================================
   Backend API & Inference
   ========================================================================== */
async function checkBackendHealth() {
  const statusPill = document.getElementById("modelStatusPill");
  if (!statusPill) return;

  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      const data = await res.json();
      isBackendConnected = true;
      statusPill.innerHTML = `<span class="status-dot online"></span> 5-Fold LightGBM Model Active (${data.models_loaded} Boosters)`;
      statusPill.classList.remove("offline");
      return;
    }
  } catch (err) {
    // Backend offline
  }

  isBackendConnected = false;
  statusPill.innerHTML = `<span class="status-dot offline"></span> Model Server Offline (Run <code>python site/server.py 8000</code>)`;
  statusPill.classList.add("offline");
}

async function triggerPrediction() {
  if (isEvaluating) return;

  const prompt = document.getElementById("pgPrompt")?.value || "";
  const respA = document.getElementById("pgRespA")?.value || "";
  const respB = document.getElementById("pgRespB")?.value || "";

  const emptyState = document.getElementById("predictionEmptyState");
  const loadingState = document.getElementById("predictionLoading");
  const box = document.getElementById("predictionBox");
  const errorBox = document.getElementById("predictionError");
  const predictBtn = document.getElementById("pgPredictBtn");

  // Show loading state, hide other views
  if (emptyState) emptyState.style.display = "none";
  if (box) box.style.display = "none";
  if (errorBox) errorBox.style.display = "none";
  if (loadingState) loadingState.style.display = "flex";

  if (predictBtn) {
    predictBtn.disabled = true;
    predictBtn.innerHTML = `<span class="spinner"></span> Evaluating 5 Fold Models...`;
  }
  isEvaluating = true;

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: prompt,
        response_a: respA,
        response_b: respB,
        feature_overrides: activeOverrides
      })
    });

    if (res.ok) {
      const data = await res.json();
      if (loadingState) loadingState.style.display = "none";
      renderPrediction(data);
      isBackendConnected = true;
      const statusPill = document.getElementById("modelStatusPill");
      if (statusPill && statusPill.classList.contains("offline")) {
        statusPill.innerHTML = `<span class="status-dot online"></span> 5-Fold LightGBM Model Active (5 Boosters)`;
        statusPill.classList.remove("offline");
      }
      return;
    } else {
      throw new Error(`Inference API returned HTTP ${res.status}`);
    }
  } catch (e) {
    console.warn("Prediction API unavailable:", e);
    if (loadingState) loadingState.style.display = "none";
    if (errorBox) {
      errorBox.style.display = "block";
      errorBox.innerHTML = `
        <div class="error-title">⚠️ Genuine Model Server Unavailable</div>
        <p>The interactive playground is connected to the genuine 5-fold LightGBM numeric model. Start the Python server locally:</p>
        <pre class="error-command">.\\.venv\\Scripts\\python.exe site/server.py 8000</pre>
        <p style="margin-top: 0.5rem; font-size: 0.8rem; color: var(--text-muted);">Then click Predict Preference again.</p>
      `;
    }
  } finally {
    isEvaluating = false;
    if (predictBtn) {
      predictBtn.disabled = false;
      predictBtn.innerHTML = `<span>▶</span> Predict Preference`;
    }
  }
}

function renderPrediction(data) {
  const box = document.getElementById("predictionBox");
  if (!box) return;

  const emptyState = document.getElementById("predictionEmptyState");
  if (emptyState) emptyState.style.display = "none";
  const loadingState = document.getElementById("predictionLoading");
  if (loadingState) loadingState.style.display = "none";
  const errorBox = document.getElementById("predictionError");
  if (errorBox) errorBox.style.display = "none";

  const probA = data.probabilities.A;
  const probB = data.probabilities.B;
  const probTie = data.probabilities.Tie;

  const setEl = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.innerText = val;
  };

  setEl("probValA", `${(probA * 100).toFixed(1)}%`);
  setEl("probValB", `${(probB * 100).toFixed(1)}%`);
  setEl("probValTie", `${(probTie * 100).toFixed(1)}%`);

  const setBar = (id, pct) => {
    const el = document.getElementById(id);
    if (el) el.style.width = `${pct}%`;
  };

  setBar("barFillA", (probA * 100).toFixed(1));
  setBar("barFillB", (probB * 100).toFixed(1));
  setBar("barFillTie", (probTie * 100).toFixed(1));

  box.className = "prediction-box";
  const badge = document.getElementById("winnerBadge");

  if (data.predicted_index === 0) {
    box.classList.add("winner-a");
    if (badge) {
      badge.className = "winner-badge a";
      badge.innerText = "Response A Preferred";
    }
  } else if (data.predicted_index === 1) {
    box.classList.add("winner-b");
    if (badge) {
      badge.className = "winner-badge b";
      badge.innerText = "Response B Preferred";
    }
  } else {
    box.classList.add("winner-tie");
    if (badge) {
      badge.className = "winner-badge tie";
      badge.innerText = "Tie Preferred";
    }
  }

  setEl("confidenceText", `Confidence: ${(data.confidence * 100).toFixed(1)}%`);
  setEl("explanationText", data.explanation);

  box.style.display = "block";
}

function copyReproCommand() {
  const textEl = document.getElementById("reproCommandText");
  if (!textEl) return;
  const text = textEl.innerText;
  navigator.clipboard.writeText(text).then(() => {
    const btn = document.querySelector(".terminal-copy-btn");
    if (btn) {
      btn.innerText = "Copied!";
      setTimeout(() => { btn.innerText = "Copy"; }, 2000);
    }
  });
}
