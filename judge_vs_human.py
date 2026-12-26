def compare(judged: list[dict], human: list[dict], field: str) -> None:
    pairs = [(h[field], j[field]) for j, h in zip(judged, human, strict=True)
             if field in h and field in j]
    n = len(pairs)
    tp = sum(h and j for h, j in pairs)  # both say yes
    tn = sum(not h and not j for h, j in pairs)
    fp = sum(j and not h for h, j in pairs)  # judge passed what I failed
    fn = sum(h and not j for h, j in pairs)  # judge failed what I passed
    agree = (tp + tn) / n
    # Cohen's kappa: agreement corrected for the agreement you'd get by chance
    p_yes = ((tp + fp) / n) * ((tp + fn) / n)
    p_no = ((tn + fn) / n) * ((tn + fp) / n)
    kappa = (agree - p_yes - p_no) / (1 - p_yes - p_no) if p_yes + p_no < 1 else 1.0
    print(f"{field:<9} n={n}  agree {tp + tn}/{n} ({agree:.0%})  kappa {kappa:.2f}  "
          f"judge too lenient {fp}, too strict {fn}")
