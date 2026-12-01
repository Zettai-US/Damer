set -euo pipefail
h=$(hostname -s)
case "$h" in
spark-9773)dc=(docker);msha=bd72130d293c04af1762cc4b3854de0590b84436bfd906921158d0c67cd41208;csha=e8b6af2cb1fa3744fa4410078960166449fa5770d1f13ea61265443b8b2abd43;;
spark-d1d8)dc=(sudo -n docker);msha=9677d6c4e820c2661f0c338a5f9ed193cce8c7a3572e5d5110bc3497a774476e;csha=07479827564b1850e1174374f76eddf7d58e703b18fe9f26cf28a8cd251e574b;;
spark-44d7)dc=(sudo -n docker);msha=0ebe4ec9ee0df5322f95cde648c3b81fb252efb6098f7e360cc88146c4a5f03b;csha=b5504b33a2d17539f7d7b722e51874909d219481434586ca7005bbe89f5385a4;;
spark-d5fe)dc=(docker);msha=4e497e3e13c5b6b86aa6fa1e668da7d37649eb0c0d382cbf42aeade0e502aee0;csha=129728fe9ffb7153e10edba18db7a6dc874a6907b930aa270e45b2f2db1aea14;;
*)exit 2;;esac
out="$HOME/damer-exp/results/073-exited-container-archive/$h"
echo "$msha  $out/manifest.json" | sha256sum -c - > "$out/removal-verification.txt"
echo "$csha  $out/containers.txt" | sha256sum -c - >> "$out/removal-verification.txt"
printf '%s\n' '93c1dd2 archived logs pushed before removal' > "$out/removal-archive-commit.txt"
: > "$out/removed-ids.txt"
: > "$out/removal.tsv"
while read -r id name state exitcode image;do
 [[ "$id" =~ ^[0-9a-f]{64}$ && "$name" == /damer-* && "$state" == exited ]] || exit 3
 current=$("${dc[@]}" inspect --format '{{.Id}} {{.Name}} {{.State.Status}}' "$id")
 [[ "$current" == "$id $name exited" ]] || exit 4
 "${dc[@]}" rm "$id" >> "$out/removed-ids.txt"
 printf '%s\t%s\t%s\tremoved\n' "$(date -u +%FT%TZ)" "$id" "${name#/}" >> "$out/removal.tsv"
done < "$out/containers.txt"
"${dc[@]}" ps -a --format '{{.ID}} {{.Names}} {{.State}}' | sed -n '/ damer-/p' > "$out/remaining-damer.txt"
remaining=$(awk '$3=="exited"{print}' "$out/remaining-damer.txt")
test -z "$remaining"
printf '%s removed=%s remaining-exited=0\n' "$h" "$(wc -l < "$out/removed-ids.txt")"
date -u +%FT%TZ > "$out/removal-complete.txt"
