"use client";
import SummaryCard from "./SummaryCard";

export default function QACard({ qa }) {
  // qa is { final_markdown, citations_index }
  return <SummaryCard summary={qa} />;
}
