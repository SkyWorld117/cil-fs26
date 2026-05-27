import argparse
import csv
import re

SCORE_REGEX = re.compile(
	r"[*`_]*sentiment\s*[_\-–—\s]*score[*`_]*\s*[:=]\s*([-+]?\d+)",
	re.IGNORECASE,
)

def parse_sentiment_score(reasoning: str):
	matches = SCORE_REGEX.findall(reasoning)
	if not matches:
		for line in reasoning.splitlines():
			line_lower = line.lower()
			if "sentiment" in line_lower and "score" in line_lower:
				num_match = re.search(r"[-+]?\d+", line)
				if num_match:
					return int(num_match.group(0))
		return None
	return int(matches[-1])

def map_score_to_label(score: int):
	if score < -2 or score > 2:
		return score - 1
	return score + 2

def evaluate_file(csv_path: str, debug_missing: bool, debug_limit: int):
	total = 0
	matched = 0
	missing = 0
	missing_samples = []

	with open(csv_path, newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for row in reader:
			total += 1
			reasoning = row.get("reasoning", "")
			label_str = row.get("label", "")
			if label_str == "":
				missing += 1
				if debug_missing and len(missing_samples) < debug_limit:
					missing_samples.append({
						"id": row.get("id"),
						"reasoning_tail": reasoning[-600:],
						"reason": "missing_label",
					})
				continue
			label = int(float(label_str))

			score = parse_sentiment_score(reasoning)
			if score is None:
				missing += 1
				if debug_missing and len(missing_samples) < debug_limit:
					missing_samples.append({
						"id": row.get("id"),
						"reasoning_tail": reasoning[-600:],
						"reason": "missing_score",
					})
				continue

			pred_label = map_score_to_label(score)
			if pred_label == label:
				matched += 1

	evaluated = total - missing
	accuracy = matched / evaluated if evaluated > 0 else 0.0
	return {
		"total": total,
		"evaluated": evaluated,
		"missing": missing,
		"matched": matched,
		"accuracy": accuracy,
		"missing_samples": missing_samples,
	}

def main(args):
	all_totals = 0
	all_matched = 0
	all_missing = 0

	for csv_path in args.csv_paths:
		stats = evaluate_file(csv_path, args.debug_missing, args.debug_limit)
		all_totals += stats["total"]
		all_matched += stats["matched"]
		all_missing += stats["missing"]

		print("=" * 80)
		print(f"File: {csv_path}")
		print(f"Total rows: {stats['total']}")
		print(f"Evaluated: {stats['evaluated']} | Missing score/label: {stats['missing']}")
		print(f"Accuracy: {stats['accuracy']:.4f} ({stats['matched']} correct)")

		if args.debug_missing and stats["missing_samples"]:
			print("Missing samples (tail):")
			for sample in stats["missing_samples"]:
				print("-" * 40)
				print(f"id: {sample['id']} | reason: {sample['reason']}")
				print(sample["reasoning_tail"])

	evaluated = all_totals - all_missing
	overall_accuracy = all_matched / evaluated if evaluated > 0 else 0.0
	print("=" * 80)
	print("Overall")
	print(f"Total rows: {all_totals}")
	print(f"Evaluated: {evaluated} | Missing score/label: {all_missing}")
	print(f"Accuracy: {overall_accuracy:.4f} ({all_matched} correct)")

if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"--csv_paths",
		nargs="+",
		default=[
			"reasoning_v3_mini_assisted/train_with_reasoning_node0_cleaned.csv",
			"reasoning_v3_mini_assisted/train_with_reasoning_node1_cleaned.csv",
			"reasoning_v3_mini_assisted/train_with_reasoning_node2_cleaned.csv",
			"reasoning_v3_mini_assisted/train_with_reasoning_node3_cleaned.csv",
			"reasoning_v3_mini_assisted/train_with_reasoning_node4_cleaned.csv",
			"reasoning_v3_mini_assisted/train_with_reasoning_node5_cleaned.csv",
			"reasoning_v3_mini_assisted/train_with_reasoning_node6_cleaned.csv",
			"reasoning_v3_mini_assisted/train_with_reasoning_node7_cleaned.csv",
			# "reasoning_v4_mini_assisted/train_with_reasoning_node0_cleaned.csv",
			# "reasoning_v4_mini_assisted/train_with_reasoning_node1_cleaned.csv",
			# "reasoning_v4_mini_assisted/train_with_reasoning_node2_cleaned.csv",
			# "reasoning_v4_mini_assisted/train_with_reasoning_node3_cleaned.csv",
			# "reasoning_v4_mini_assisted/train_with_reasoning_node4_cleaned.csv",
			# "reasoning_v4_mini_assisted/train_with_reasoning_node5_cleaned.csv",
			# "reasoning_v4_mini_assisted/train_with_reasoning_node6_cleaned.csv",
			# "reasoning_v4_mini_assisted/train_with_reasoning_node7_cleaned.csv",
		],
		help="Paths to reasoning CSV files.",
	)
	parser.add_argument(
		"--debug_missing",
		action="store_true",
		help="Print a few missing-score/label examples per file.",
	)
	parser.add_argument(
		"--debug_limit",
		type=int,
		default=3,
		help="Max missing examples to print per file.",
	)
	args = parser.parse_args()
	main(args)
