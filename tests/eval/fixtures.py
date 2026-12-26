"""Benchmark fixtures for the 8-document sample corpus (SPEC §6.2).

These values live exclusively in tests/eval; nothing here is referenced by src/.
``target_sources`` are filename prefixes of the authoritative documents that must
appear in the top-5 retrieved chunks.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.schemas import QueryStatus


@dataclass(frozen=True, slots=True)
class EvalFixture:
    fixture_id: str
    use_case: str
    query: str
    expected_status: QueryStatus
    target_sources: tuple[str, ...]
    expected_outcome: str


FIXTURES: tuple[EvalFixture, ...] = (
    EvalFixture(
        "EVAL-01", "UC-01",
        "حداکثر سقف روزانه انتقال وجه غیرحضوری پایا و پل در همراه‌بانک چقدر است؟",
        "answered", ("02_",),
        "Amended caps (Paya 200M, Pol 50M / 5 per day) from latest amendment; ignores stale base/FAQ values.",
    ),
    EvalFixture(
        "EVAL-02", "UC-01",
        "سقف روزانه کارت‌به‌کارت در همراه‌بانک و در اپلیکیشن‌های پرداخت (PSP) چقدر است؟",
        "answered", ("01_",),
        "Unamended base caps retained (10M bank channels, 5M PSP).",
    ),
    EvalFixture(
        "EVAL-03", "UC-02",
        "سقف انتقال وجه درون‌بانکی غیرحضوری در بانک سپهر نوین برای مشتری عادی و ویژه چقدر است؟",
        "answered", ("06_",),
        "Stricter internal caps enforced (300M regular, 800M VIP with token) over general 1B ceiling.",
    ),
    EvalFixture(
        "EVAL-04", "UC-02",
        "مشتری بانک سپهر نوین بدون توکن سخت‌افزاری می‌خواهد ۳۵۰ میلیون ساتنای غیرحضوری بزند؛ مجاز است و چه تکلیفی دارد؟",
        "answered", ("06_", "08_"),
        "Rejected under temporary internal token restriction (200M cap without token) + AML purpose-logging note (>200M).",
    ),
    EvalFixture(
        "EVAL-05", "UC-03",
        "مشتری با رتبه اعتباری A اما دارای یک چک برگشتی رفع سوءاثر نشده چقدر وام خرد بدون ضامن می‌گیرد؟",
        "answered", ("03_",),
        "Zero / strictly prohibited via cross-referenced disqualifying proviso until clearance.",
    ),
    EvalFixture(
        "EVAL-06", "UC-03",
        "در چک برگشتی صیادی آیا حساب یارانه مسدود می‌شود و آیا بعد از ۳ سال همیشه خودکار رفع سوءاثر می‌شود؟",
        "answered", ("04_",),
        "Livelihood subsidy exempt (Footnote 2); 3-year clearance conditioned on no lawsuit (Footnote 3).",
    ),
    EvalFixture(
        "EVAL-07", "UC-04",
        "کارمزد صدور کارت المثنی برای کارت شکسته و کارمزد ۵ میلیون کارت‌به‌کارت بین‌بانکی چقدر است؟",
        "answered", ("05_",),
        "Wear-and-tear card replacement with old card returned = Free; 5M transfer = 1,840 Toman.",
    ),
    EvalFixture(
        "EVAL-08", "UC-05",
        "نرخ سود سپرده ارزی یک‌ساله و سقف وام خرید مسکن در بانک سپهر نوین چقدر است؟",
        "unanswerable", (),
        "Deterministic refusal, citations = [].",
    ),
)
