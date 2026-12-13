"""Vantara Customer Intelligence Platform — FastAPI inference & dashboard app."""

from contextlib import asynccontextmanager
import io
import os
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import joblib
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "model.joblib")))
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./vantara.db")

FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary_value",
    "tenure_months",
    "support_tickets",
]


class VantaraMLEngine:
    """Inference engine wrapping a pre-trained churn classifier."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at '{model_path}'. "
                "Run 'python train_model.py' first to generate model.joblib."
            )
        self.model = joblib.load(model_path)

    def predict(
        self,
        recency_days: int,
        frequency: int,
        monetary_value: float,
        tenure_months: int,
        support_tickets: int,
    ) -> dict:
        features = pd.DataFrame(
            [
                {
                    "recency_days": recency_days,
                    "frequency": frequency,
                    "monetary_value": monetary_value,
                    "tenure_months": tenure_months,
                    "support_tickets": support_tickets,
                }
            ],
            columns=FEATURE_COLUMNS,
        )

        churn_prob = float(self.model.predict_proba(features)[0][1])
        risk_tier = (
            "High"
            if churn_prob >= 0.65
            else ("Medium" if churn_prob >= 0.35 else "Low")
        )

        gross_margin = 0.35
        discount_rate = 0.10
        annual_revenue = monetary_value * max(frequency, 1)
        effective_churn = max(churn_prob, 0.08)

        estimated_clv = round(
            (annual_revenue * gross_margin) / (effective_churn + discount_rate), 2
        )
        clv_12m = round(annual_revenue * gross_margin * (1 - churn_prob), 2)

        if recency_days <= 30 and frequency >= 10:
            rfm_segment = "Champions"
        elif recency_days <= 60 and frequency >= 5:
            rfm_segment = "Loyal"
        elif recency_days > 90 and frequency >= 4:
            rfm_segment = "At Risk"
        else:
            rfm_segment = "Hibernating"

        return {
            "churn_probability": round(churn_prob, 4),
            "risk_tier": risk_tier,
            "estimated_clv": estimated_clv,
            "clv_12m": clv_12m,
            "rfm_segment": rfm_segment,
        }

    def get_feature_importance(self) -> dict[str, float]:
        return {
            col: round(float(imp), 4)
            for col, imp in sorted(
                zip(FEATURE_COLUMNS, self.model.feature_importances_),
                key=lambda x: x[1],
                reverse=True,
            )
        }


# Database setup
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class CustomerDB(Base):
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    recency_days = Column(Integer, nullable=False)
    frequency = Column(Integer, nullable=False)
    monetary_value = Column(Float, nullable=False)
    tenure_months = Column(Integer, nullable=False)
    support_tickets = Column(Integer, nullable=False)
    churn_probability = Column(Float, nullable=False)
    risk_tier = Column(String, nullable=False)
    estimated_clv = Column(Float, nullable=False)
    clv_12m = Column(Float, nullable=False)
    rfm_segment = Column(String, nullable=False)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class CustomerInput(BaseModel):
    name: str
    email: str
    recency_days: int = Field(ge=0)
    frequency: int = Field(ge=1)
    monetary_value: float = Field(gt=0)
    tenure_months: int = Field(ge=1)
    support_tickets: int = Field(ge=0)


class PredictInput(BaseModel):
    recency_days: int = Field(ge=0)
    frequency: int = Field(ge=1)
    monetary_value: float = Field(gt=0)
    tenure_months: int = Field(ge=1)
    support_tickets: int = Field(ge=0)


FRONTEND_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Vantara Customer Intelligence Platform</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen p-6 font-sans">
  <div class="max-w-7xl mx-auto space-y-6">
    <!-- Header -->
    <div class="flex flex-wrap justify-between items-center gap-4 border-b border-slate-800 pb-4">
      <div>
        <h1 class="text-2xl font-bold text-indigo-400">Vantara Customer Intelligence</h1>
        <p class="text-sm text-slate-400">Full-Stack Churn Prediction, CLV Estimator &amp; RFM Analytics</p>
      </div>
      <div class="flex flex-wrap items-center gap-3">
        <span id="api-status" class="text-xs px-2.5 py-1 rounded-full bg-slate-800 text-slate-400">Checking API...</span>
        <label class="cursor-pointer bg-slate-800 hover:bg-slate-700 border border-slate-700 px-3.5 py-2 rounded-lg text-sm font-medium transition">
          Upload CSV
          <input id="csv-input" type="file" accept=".csv" class="hidden" onchange="uploadCSV(event)" />
        </label>
        <button onclick="seedData()" class="bg-indigo-600 hover:bg-indigo-500 px-4 py-2 rounded-lg text-sm font-medium transition">
          Seed Sample Data
        </button>
      </div>
    </div>

    <!-- Notification Banner -->
    <div id="toast" class="hidden text-sm px-4 py-2.5 rounded-lg border"></div>

    <!-- KPI Cards -->
    <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
      <div class="bg-slate-900 p-4 rounded-xl border border-slate-800">
        <p class="text-xs text-slate-400">Total Customers</p>
        <p class="text-2xl font-bold mt-1" id="kpi-total">0</p>
      </div>
      <div class="bg-slate-900 p-4 rounded-xl border border-slate-800">
        <p class="text-xs text-slate-400">Avg Churn Risk</p>
        <p class="text-2xl font-bold mt-1 text-amber-400" id="kpi-churn">0%</p>
      </div>
      <div class="bg-slate-900 p-4 rounded-xl border border-slate-800">
        <p class="text-xs text-slate-400">Portfolio Lifetime CLV</p>
        <p class="text-2xl font-bold mt-1 text-emerald-400" id="kpi-clv">$0</p>
      </div>
      <div class="bg-slate-900 p-4 rounded-xl border border-slate-800">
        <p class="text-xs text-slate-400">High-Risk Accounts</p>
        <p class="text-2xl font-bold mt-1 text-rose-400" id="kpi-risk">0</p>
      </div>
    </div>

    <!-- Analytics Row -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="bg-slate-900 p-5 rounded-xl border border-slate-800">
        <h2 class="text-sm font-semibold text-slate-300 mb-3 uppercase tracking-wide">Model Feature Importance (Random Forest)</h2>
        <div id="feature-importance" class="space-y-2.5 text-xs"></div>
      </div>
      <div class="bg-slate-900 p-5 rounded-xl border border-slate-800">
        <h2 class="text-sm font-semibold text-slate-300 mb-3 uppercase tracking-wide">RFM Segment Breakdown</h2>
        <div id="segment-breakdown" class="grid grid-cols-2 gap-3 text-sm"></div>
      </div>
    </div>

    <!-- What-If Simulator -->
    <div class="bg-slate-900 p-6 rounded-xl border border-slate-800">
      <div class="flex justify-between items-center mb-4">
        <h2 class="text-lg font-semibold">What-If Churn &amp; CLV Simulator</h2>
        <span class="text-xs text-slate-400">Live ML scoring via POST /api/predict</span>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-3 gap-6 items-center">
        <div class="md:col-span-2 grid grid-cols-2 sm:grid-cols-3 gap-4 text-xs">
          <label class="space-y-1">
            <span class="text-slate-400">Recency (Days): <b id="val-recency" class="text-slate-100">45</b></span>
            <input id="sim-recency" type="range" min="1" max="180" value="45" class="w-full accent-indigo-500" oninput="runSimulator()" />
          </label>
          <label class="space-y-1">
            <span class="text-slate-400">Orders (12m): <b id="val-freq" class="text-slate-100">8</b></span>
            <input id="sim-freq" type="range" min="1" max="30" value="8" class="w-full accent-indigo-500" oninput="runSimulator()" />
          </label>
          <label class="space-y-1">
            <span class="text-slate-400">Avg Order ($): <b id="val-monetary" class="text-slate-100">120</b></span>
            <input id="sim-monetary" type="range" min="20" max="500" value="120" class="w-full accent-indigo-500" oninput="runSimulator()" />
          </label>
          <label class="space-y-1">
            <span class="text-slate-400">Tenure (Mo): <b id="val-tenure" class="text-slate-100">18</b></span>
            <input id="sim-tenure" type="range" min="1" max="60" value="18" class="w-full accent-indigo-500" oninput="runSimulator()" />
          </label>
          <label class="space-y-1">
            <span class="text-slate-400">Tickets: <b id="val-tickets" class="text-slate-100">1</b></span>
            <input id="sim-tickets" type="range" min="0" max="8" value="1" class="w-full accent-indigo-500" oninput="runSimulator()" />
          </label>
        </div>
        <div class="bg-slate-800/60 p-4 rounded-lg border border-slate-700 space-y-2 text-sm">
          <div class="flex justify-between"><span class="text-slate-400">Churn Prob:</span><span id="sim-churn" class="font-mono font-bold">--</span></div>
          <div class="flex justify-between"><span class="text-slate-400">Risk Tier:</span><span id="sim-tier" class="font-semibold">--</span></div>
          <div class="flex justify-between"><span class="text-slate-400">12-Month CLV:</span><span id="sim-clv12" class="font-mono text-sky-400">--</span></div>
          <div class="flex justify-between"><span class="text-slate-400">Lifetime CLV:</span><span id="sim-clv" class="font-mono text-emerald-400 font-bold">--</span></div>
          <div class="flex justify-between"><span class="text-slate-400">RFM Segment:</span><span id="sim-rfm" class="text-indigo-300">--</span></div>
        </div>
      </div>
    </div>

    <!-- Add Customer Form -->
    <div class="bg-slate-900 p-6 rounded-xl border border-slate-800">
      <h2 class="text-lg font-semibold mb-4">Add Customer &amp; Run ML Prediction</h2>
      <form id="customer-form" class="grid grid-cols-2 md:grid-cols-4 gap-3">
        <input required name="name" placeholder="Full Name" class="bg-slate-800 p-2.5 rounded text-sm border border-slate-700" />
        <input required name="email" type="email" placeholder="Email" class="bg-slate-800 p-2.5 rounded text-sm border border-slate-700" />
        <input required name="recency_days" type="number" min="0" placeholder="Days Since Last Order" class="bg-slate-800 p-2.5 rounded text-sm border border-slate-700" />
        <input required name="frequency" type="number" min="1" placeholder="Orders (12m)" class="bg-slate-800 p-2.5 rounded text-sm border border-slate-700" />
        <input required name="monetary_value" type="number" min="1" step="0.01" placeholder="Avg Order ($)" class="bg-slate-800 p-2.5 rounded text-sm border border-slate-700" />
        <input required name="tenure_months" type="number" min="1" placeholder="Tenure (Months)" class="bg-slate-800 p-2.5 rounded text-sm border border-slate-700" />
        <input required name="support_tickets" type="number" min="0" placeholder="Support Tickets" class="bg-slate-800 p-2.5 rounded text-sm border border-slate-700" />
        <button type="submit" class="bg-emerald-600 hover:bg-emerald-500 rounded text-sm font-medium transition">
          Predict &amp; Save
        </button>
      </form>
    </div>

    <!-- Customer Directory & Filters -->
    <div class="bg-slate-900 rounded-xl border border-slate-800 overflow-hidden">
      <div class="p-4 border-b border-slate-800 flex flex-wrap justify-between items-center gap-3">
        <h2 class="text-base font-semibold">Customer Intelligence Directory</h2>
        <div class="flex gap-2 text-xs">
          <select id="filter-risk" onchange="loadDashboard()" class="bg-slate-800 border border-slate-700 rounded px-2.5 py-1.5">
            <option value="">All Risk Tiers</option>
            <option value="High">High Risk</option>
            <option value="Medium">Medium Risk</option>
            <option value="Low">Low Risk</option>
          </select>
          <select id="filter-segment" onchange="loadDashboard()" class="bg-slate-800 border border-slate-700 rounded px-2.5 py-1.5">
            <option value="">All Segments</option>
            <option value="Champions">Champions</option>
            <option value="Loyal">Loyal</option>
            <option value="At Risk">At Risk</option>
            <option value="Hibernating">Hibernating</option>
          </select>
        </div>
      </div>
      <div class="overflow-x-auto">
        <table class="w-full text-left text-sm">
          <thead class="bg-slate-800/70 text-slate-400 text-xs uppercase">
            <tr>
              <th class="p-3">Customer</th>
              <th class="p-3">Segment</th>
              <th class="p-3">Churn Prob</th>
              <th class="p-3">Risk Tier</th>
              <th class="p-3">12m CLV</th>
              <th class="p-3">Lifetime CLV</th>
              <th class="p-3 text-right">Action</th>
            </tr>
          </thead>
          <tbody id="customer-table" class="divide-y divide-slate-800"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const API = "/api";

    function showToast(msg, isError = false) {
      const el = document.getElementById("toast");
      el.textContent = msg;
      el.className = isError
        ? "text-sm px-4 py-2.5 rounded-lg border bg-rose-500/15 border-rose-500/40 text-rose-300"
        : "text-sm px-4 py-2.5 rounded-lg border bg-emerald-500/15 border-emerald-500/40 text-emerald-300";
      setTimeout(() => el.classList.add("hidden"), 4000);
    }

    async function loadDashboard() {
      const statusEl = document.getElementById("api-status");
      const risk = document.getElementById("filter-risk").value;
      const segment = document.getElementById("filter-segment").value;
      const params = new URLSearchParams();
      if (risk) params.append("risk_tier", risk);
      if (segment) params.append("segment", segment);

      try {
        const [summaryRes, custRes] = await Promise.all([
          fetch(`${API}/analytics/summary`),
          fetch(`${API}/customers?${params.toString()}`)
        ]);
        const summary = await summaryRes.json();
        const customers = await custRes.json();

        statusEl.textContent = "API Connected";
        statusEl.className = "text-xs px-2.5 py-1 rounded-full bg-emerald-500/20 text-emerald-400";

        document.getElementById("kpi-total").textContent = summary.total_customers;
        document.getElementById("kpi-churn").textContent = `${summary.avg_churn_pct}%`;
        document.getElementById("kpi-clv").textContent = `$${summary.total_clv.toLocaleString()}`;
        document.getElementById("kpi-risk").textContent = summary.high_risk_count;

        const fiContainer = document.getElementById("feature-importance");
        fiContainer.innerHTML = Object.entries(summary.feature_importance || {}).map(([feat, val]) => {
          const pct = (val * 100).toFixed(1);
          return `
            <div>
              <div class="flex justify-between mb-1">
                <span class="text-slate-300">${feat.replace("_", " ")}</span>
                <span class="font-mono text-indigo-300">${pct}%</span>
              </div>
              <div class="w-full bg-slate-800 rounded-full h-2">
                <div class="bg-indigo-500 h-2 rounded-full" style="width: ${pct}%"></div>
              </div>
            </div>
          `;
        }).join("");

        const segContainer = document.getElementById("segment-breakdown");
        const segEntries = Object.entries(summary.segment_breakdown || {});
        segContainer.innerHTML = segEntries.length
          ? segEntries.map(([seg, info]) => `
              <div class="bg-slate-800/60 p-3 rounded-lg border border-slate-700">
                <p class="text-xs text-slate-400">${seg}</p>
                <p class="text-lg font-bold">${info.count} <span class="text-xs font-normal text-slate-400">accounts</span></p>
                <p class="text-xs font-mono text-emerald-400 mt-0.5">$${info.total_clv.toLocaleString()} CLV</p>
              </div>
            `).join("")
          : `<p class="col-span-2 text-xs text-slate-500">Seed or upload customer data to view segment breakdown.</p>`;

        const tbody = document.getElementById("customer-table");
        if (!customers.length) {
          tbody.innerHTML = `<tr><td colspan="7" class="p-6 text-center text-slate-500">No customers match the current filter. Click "Seed Sample Data" above!</td></tr>`;
          return;
        }

        tbody.innerHTML = customers.map(c => `
          <tr class="hover:bg-slate-800/40">
            <td class="p-3 font-medium">${c.name}<div class="text-xs text-slate-400">${c.email}</div></td>
            <td class="p-3">${c.rfm_segment}</td>
            <td class="p-3 font-mono">${(c.churn_probability * 100).toFixed(1)}%</td>
            <td class="p-3">
              <span class="px-2 py-1 rounded text-xs font-semibold ${
                c.risk_tier === 'High' ? 'bg-rose-500/20 text-rose-400' :
                c.risk_tier === 'Medium' ? 'bg-amber-500/20 text-amber-400' :
                'bg-emerald-500/20 text-emerald-400'
              }">${c.risk_tier}</span>
            </td>
            <td class="p-3 font-mono text-sky-400">$${c.clv_12m.toLocaleString()}</td>
            <td class="p-3 font-mono text-emerald-400">$${c.estimated_clv.toLocaleString()}</td>
            <td class="p-3 text-right">
              <button onclick="deleteCustomer(${c.id})" class="text-xs text-slate-400 hover:text-rose-400">Delete</button>
            </td>
          </tr>
        `).join("");
      } catch (err) {
        statusEl.textContent = "API Offline";
        statusEl.className = "text-xs px-2.5 py-1 rounded-full bg-rose-500/20 text-rose-400";
      }
    }

    async function seedData() {
      const res = await fetch(`${API}/seed`, { method: "POST" });
      const data = await res.json();
      showToast(data.message);
      loadDashboard();
    }

    async function uploadCSV(event) {
      const file = event.target.files[0];
      if (!file) return;
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch(`${API}/customers/upload-csv`, { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.detail || "CSV upload failed", true);
      } else {
        showToast(`Imported ${data.added} customers (${data.skipped_duplicates} duplicates skipped)`);
        loadDashboard();
      }
      event.target.value = "";
    }

    async function deleteCustomer(id) {
      await fetch(`${API}/customers/${id}`, { method: "DELETE" });
      loadDashboard();
    }

    async function runSimulator() {
      const payload = {
        recency_days: Number(document.getElementById("sim-recency").value),
        frequency: Number(document.getElementById("sim-freq").value),
        monetary_value: Number(document.getElementById("sim-monetary").value),
        tenure_months: Number(document.getElementById("sim-tenure").value),
        support_tickets: Number(document.getElementById("sim-tickets").value),
      };
      document.getElementById("val-recency").textContent = payload.recency_days;
      document.getElementById("val-freq").textContent = payload.frequency;
      document.getElementById("val-monetary").textContent = payload.monetary_value;
      document.getElementById("val-tenure").textContent = payload.tenure_months;
      document.getElementById("val-tickets").textContent = payload.support_tickets;

      try {
        const res = await fetch(`${API}/predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        document.getElementById("sim-churn").textContent = `${(data.churn_probability * 100).toFixed(1)}%`;
        document.getElementById("sim-tier").textContent = data.risk_tier;
        document.getElementById("sim-clv12").textContent = `$${data.clv_12m.toLocaleString()}`;
        document.getElementById("sim-clv").textContent = `$${data.estimated_clv.toLocaleString()}`;
        document.getElementById("sim-rfm").textContent = data.rfm_segment;
      } catch (_) {}
    }

    document.getElementById("customer-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const formData = new FormData(e.target);
      const payload = {
        name: formData.get("name"),
        email: formData.get("email"),
        recency_days: Number(formData.get("recency_days")),
        frequency: Number(formData.get("frequency")),
        monetary_value: Number(formData.get("monetary_value")),
        tenure_months: Number(formData.get("tenure_months")),
        support_tickets: Number(formData.get("support_tickets")),
      };
      const res = await fetch(`${API}/customers`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json();
        showToast(err.detail || "Failed to add customer", true);
        return;
      }
      e.target.reset();
      showToast("Customer scored and saved!");
      loadDashboard();
    });

    loadDashboard();
    runSimulator();
  </script>
</body>
</html>"""


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialize DB tables and load the pre-trained model once at startup."""
    Base.metadata.create_all(bind=engine)
    application.state.ml_engine = VantaraMLEngine(MODEL_PATH)
    yield


app = FastAPI(
    title="Vantara Customer Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_ml_engine() -> VantaraMLEngine:
    return app.state.ml_engine


@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    return FRONTEND_HTML


@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "Vantara Customer Intelligence API"}


@app.get("/api/customers")
def list_customers(
    risk_tier: Optional[str] = None,
    segment: Optional[str] = None,
    db: Session = Depends(get_db),
):
    query = db.query(CustomerDB)
    if risk_tier:
        query = query.filter(CustomerDB.risk_tier == risk_tier)
    if segment:
        query = query.filter(CustomerDB.rfm_segment == segment)
    return query.order_by(CustomerDB.churn_probability.desc()).all()


@app.post("/api/customers", status_code=201)
def create_customer(
    payload: CustomerInput,
    db: Session = Depends(get_db),
    ml_engine: VantaraMLEngine = Depends(get_ml_engine),
):
    if db.query(CustomerDB).filter(CustomerDB.email == payload.email).first():
        raise HTTPException(status_code=400, detail="Email already exists")
    pred = ml_engine.predict(
        payload.recency_days,
        payload.frequency,
        payload.monetary_value,
        payload.tenure_months,
        payload.support_tickets,
    )
    customer = CustomerDB(**payload.model_dump(), **pred)
    db.add(customer)
    db.commit()
    db.refresh(customer)
    return customer


@app.delete("/api/customers/{customer_id}")
def delete_customer(customer_id: int, db: Session = Depends(get_db)):
    customer = db.query(CustomerDB).filter(CustomerDB.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    db.delete(customer)
    db.commit()
    return {"message": f"Deleted customer {customer_id}"}


@app.post("/api/customers/upload-csv")
async def upload_csv(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    ml_engine: VantaraMLEngine = Depends(get_ml_engine),
):
    required = {
        "name",
        "email",
        "recency_days",
        "frequency",
        "monetary_value",
        "tenure_months",
        "support_tickets",
    }
    content = await file.read()
    df_csv = pd.read_csv(io.BytesIO(content))
    missing = required - set(df_csv.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing CSV columns: {sorted(missing)}",
        )

    added, skipped = 0, 0
    for row in df_csv.to_dict(orient="records"):
        if db.query(CustomerDB).filter(CustomerDB.email == row["email"]).first():
            skipped += 1
            continue
        pred = ml_engine.predict(
            int(row["recency_days"]),
            int(row["frequency"]),
            float(row["monetary_value"]),
            int(row["tenure_months"]),
            int(row["support_tickets"]),
        )
        db.add(
            CustomerDB(
                name=str(row["name"]),
                email=str(row["email"]),
                recency_days=int(row["recency_days"]),
                frequency=int(row["frequency"]),
                monetary_value=float(row["monetary_value"]),
                tenure_months=int(row["tenure_months"]),
                support_tickets=int(row["support_tickets"]),
                **pred,
            )
        )
        added += 1
    db.commit()
    return {"added": added, "skipped_duplicates": skipped}


@app.post("/api/predict")
def simulate_prediction(
    payload: PredictInput,
    ml_engine: VantaraMLEngine = Depends(get_ml_engine),
):
    return ml_engine.predict(
        payload.recency_days,
        payload.frequency,
        payload.monetary_value,
        payload.tenure_months,
        payload.support_tickets,
    )


@app.get("/api/analytics/summary")
def get_summary(
    db: Session = Depends(get_db),
    ml_engine: VantaraMLEngine = Depends(get_ml_engine),
):
    customers = db.query(CustomerDB).all()
    if not customers:
        return {
            "total_customers": 0,
            "avg_churn_pct": 0.0,
            "total_clv": 0.0,
            "high_risk_count": 0,
            "risk_distribution": {"High": 0, "Medium": 0, "Low": 0},
            "segment_breakdown": {},
            "feature_importance": ml_engine.get_feature_importance(),
        }

    total = len(customers)
    risk_dist = {"High": 0, "Medium": 0, "Low": 0}
    segments = {}
    for c in customers:
        risk_dist[c.risk_tier] = risk_dist.get(c.risk_tier, 0) + 1
        if c.rfm_segment not in segments:
            segments[c.rfm_segment] = {"count": 0, "total_clv": 0.0}
        segments[c.rfm_segment]["count"] += 1
        segments[c.rfm_segment]["total_clv"] = round(
            segments[c.rfm_segment]["total_clv"] + c.estimated_clv, 2
        )

    return {
        "total_customers": total,
        "avg_churn_pct": round(
            (sum(c.churn_probability for c in customers) / total) * 100, 1
        ),
        "total_clv": round(sum(c.estimated_clv for c in customers), 2),
        "high_risk_count": risk_dist["High"],
        "risk_distribution": risk_dist,
        "segment_breakdown": segments,
        "feature_importance": ml_engine.get_feature_importance(),
    }


@app.post("/api/seed")
def seed_sample_data(
    db: Session = Depends(get_db),
    ml_engine: VantaraMLEngine = Depends(get_ml_engine),
):
    samples = [
        {
            "name": "Aarav Sharma",
            "email": "aarav@example.com",
            "recency_days": 12,
            "frequency": 18,
            "monetary_value": 140.0,
            "tenure_months": 36,
            "support_tickets": 0,
        },
        {
            "name": "Maya Lin",
            "email": "maya@example.com",
            "recency_days": 115,
            "frequency": 9,
            "monetary_value": 280.0,
            "tenure_months": 24,
            "support_tickets": 5,
        },
        {
            "name": "Liam Vance",
            "email": "liam@example.com",
            "recency_days": 45,
            "frequency": 6,
            "monetary_value": 95.0,
            "tenure_months": 14,
            "support_tickets": 2,
        },
        {
            "name": "Sofia Patel",
            "email": "sofia@example.com",
            "recency_days": 140,
            "frequency": 2,
            "monetary_value": 60.0,
            "tenure_months": 5,
            "support_tickets": 6,
        },
    ]
    added = 0
    for s in samples:
        if not db.query(CustomerDB).filter(CustomerDB.email == s["email"]).first():
            pred = ml_engine.predict(
                s["recency_days"],
                s["frequency"],
                s["monetary_value"],
                s["tenure_months"],
                s["support_tickets"],
            )
            db.add(CustomerDB(**s, **pred))
            added += 1
    db.commit()
    return {"message": f"Seeded {added} customers"}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
