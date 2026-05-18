import re

class DocumentAnalyzer:
    """
    Analyzes document content to determine the most effective chunking strategy.
    Uses multi-faceted structural heuristics (list detection, line length, empty line ratio)
    to make an intelligent decision between fixed-size and semantic dynamic chunking.
    """

    def analyze(self, text: str) -> str:
        """
        Evaluates text structure heuristically to decide between 'fixed' and 'dynamic' chunking.
        
        Args:
            text (str): The full document text.
            
        Returns:
            str: The chosen strategy ('fixed' or 'dynamic').
        """
        if not text or not text.strip():
            return 'fixed'

        lines = text.split('\n')
        total_lines_count = len(lines)
        non_empty_lines = [line.strip() for line in lines if line.strip()]
        
        if not non_empty_lines:
            return 'fixed'
            
        # Heuristic 1: Average line length of non-empty lines
        avg_line_length = sum(len(line) for line in non_empty_lines) / len(non_empty_lines)
        
        # Heuristic 2: Bullet/List markers ratio
        # Matches common Arabic and Western list markers:
        # - Bullets: -, *, •, ⁃, ‣
        # - Numbered: 1., 2), 1-, (1)
        # - Arabic letters: أ-, ب), (أ)
        list_marker_pattern = re.compile(
            r'^(?:[\-\*\•\⁃\‣]|\d+[\.\)\-]?|\([\d\w]\)|[أبجدهوزحطيكلمنصعفصقرستثخذضظغ][\.\)\-]?)\s+'
        )
        bullet_lines_count = sum(1 for line in non_empty_lines if list_marker_pattern.match(line))
        bullet_ratio = bullet_lines_count / len(non_empty_lines)
        
        # Heuristic 3: Empty lines ratio
        empty_lines_count = total_lines_count - len(non_empty_lines)
        empty_line_ratio = empty_lines_count / total_lines_count if total_lines_count > 0 else 0
        
        # Heuristic 4: Structural tables / separators (e.g. '|', '\t', '  ')
        table_lines_count = sum(1 for line in non_empty_lines if '|' in line or '\t' in line or '   ' in line)
        table_ratio = table_lines_count / len(non_empty_lines)

        # Print debug/analytical log
        try:
            print(f"[DocumentAnalyzer] Analytics - Lines: {total_lines_count}, Avg Length: {avg_line_length:.1f}, Bullet Ratio: {bullet_ratio:.1%}, Empty Ratio: {empty_line_ratio:.1%}, Table Ratio: {table_ratio:.1%}")
        except OSError:
            pass

        # DECISION LOGIC:
        # 1. If it contains a significant amount of table markers or tabs, it's structured -> Fixed
        if table_ratio > 0.05:
            return 'fixed'
            
        # 2. If bullet/list markers are highly prevalent (e.g., > 12%), it's structured lists -> Fixed
        if bullet_ratio > 0.12:
            return 'fixed'
            
        # 3. If there is a massive amount of empty spacing/short lines (e.g., logs/forms) -> Fixed
        if empty_line_ratio > 0.40 and avg_line_length < 60:
            return 'fixed'
            
        # 4. If the average line length is reasonably long (indicates continuous paragraphs/prose) -> Dynamic (Semantic)
        if avg_line_length > 70:
            return 'dynamic'
            
        # Default fallback
        return 'fixed'
