import re
from pathlib import Path
from typing import List, Tuple, Dict
from mkv_core.utils import SRT_TIME_RE, TAG_ANGLE_RE, TAG_BRACE_RE, SPACES_RE, PLACEHOLDER_PATTERN

class SubtitleProcessor:
    """Handles parsing, masking tags, and reconstructing subtitles."""
    
    def __init__(self, format_type: str):
        self.format_type = format_type.lower()
        self.running_id = 1

    def is_dialogue_line(self, line: str) -> bool:
        if self.format_type == 'ass':
            return line.startswith('Dialogue:')
        else: # srt, vtt
            # It's a dialogue line if it's not a timer, not a pure number, and not empty
            return not (line.strip().isdigit() or SRT_TIME_RE.search(line) or not line.strip())

    def split_blocks(self, text: str) -> List[List[str]]:
        """Splits full text into logical blocks (header/lines)."""
        lines = text.splitlines()
        blocks = []
        
        if self.format_type == 'ass':
            header_lines = []
            dialogue_lines = []
            in_events = False
            for line in lines:
                if line.startswith('[Events]'):
                    in_events = True
                    header_lines.append(line)
                elif line.startswith('[') and in_events:
                    in_events = False
                    header_lines.append(line)
                elif line.startswith('Dialogue:'):
                    dialogue_lines.append([line])
                else:
                    header_lines.append(line)
            if header_lines:
                blocks.append(header_lines)
            blocks.extend(dialogue_lines)
        
        else: # SRT/VTT
            current_block = []
            for line in lines:
                if line.strip():
                    current_block.append(line)
                else:
                    if current_block:
                        blocks.append(current_block)
                        current_block = []
            if current_block:
                blocks.append(current_block)
                
        return blocks

    def clean_text_for_translation(self, text: str) -> str:
        """Extracts visible text, removing tags for the translator."""
        t = text
        if self.format_type == 'ass':
            parts = text.split(',', 9)
            if len(parts) >= 10:
                raw_text = parts[9]
                # Remove {tags} and replace \N with space
                t = re.sub(r'\{[^}]*\}', '', raw_text)
                t = re.sub(r'\\[Nn]', ' ', t)
        else:
            t = TAG_ANGLE_RE.sub("", t)
            t = TAG_BRACE_RE.sub("", t)
        
        return SPACES_RE.sub(" ", t).strip()

    def mask_text(self, original_line: str, unique_id: int) -> str:
        """Replaces visible text with a placeholder ID, preserving tags."""
        placeholder = f"{unique_id}__MKV_PH__"
        
        if self.format_type == 'ass':
            parts = original_line.split(',', 9)
            if len(parts) >= 10:
                dialog_text = parts[9]
                # Split by tags {..} or newlines \N
                tokens = re.split(r'(\{[^}]*\}|\\[Nn])', dialog_text)
                new_tokens = []
                inserted = False
                for token in tokens:
                    if re.match(r'\{[^}]*\}|\\[Nn]', token):
                        new_tokens.append(token)
                    elif token.strip():
                        if not inserted:
                            new_tokens.append(placeholder)
                            inserted = True
                    else:
                        new_tokens.append(token) # keep spaces
                
                if not inserted: # If it was just whitespace or empty
                    return original_line
                    
                parts[9] = "".join(new_tokens)
                return ','.join(parts)
            return original_line
            
        else: # SRT/VTT
            parts = re.split(r'(<[^>]+>|{[^}]+})', original_line)
            new_parts = []
            inserted = False
            for part in parts:
                is_tag = TAG_ANGLE_RE.fullmatch(part) or TAG_BRACE_RE.fullmatch(part)
                if is_tag or not part.strip():
                    new_parts.append(part)
                else:
                    if not inserted:
                        new_parts.append(placeholder)
                        inserted = True
            
            if inserted:
                return "".join(new_parts)
            return placeholder

    def prepare_translation_data(self, blocks: List[List[str]]) -> Tuple[List[str], List[List[str]], List[Tuple]]:
        """
        Returns:
            1. List of "ID-Text" strings for translation.
            2. List of blocks with placeholders.
            3. Mapping info (optional usage).
        """
        lines_to_translate = []
        placeholder_blocks = []
        id_map = []
        
        for b_idx, block in enumerate(blocks):
            new_block = []
            for l_idx, line in enumerate(block):
                if not self.is_dialogue_line(line):
                    new_block.append(line)
                    continue
                
                cleaned = self.clean_text_for_translation(line)
                if not cleaned:
                    new_block.append(line)
                    continue
                
                masked_line = self.mask_text(line, self.running_id)
                lines_to_translate.append(f"{self.running_id}-{cleaned}")
                id_map.append((b_idx, l_idx, self.running_id))
                new_block.append(masked_line)
                self.running_id += 1
            placeholder_blocks.append(new_block)
            
        return lines_to_translate, placeholder_blocks, id_map

    def inject_translations(self, placeholder_blocks: List[List[str]], translations: Dict[str, str]) -> List[List[str]]:
        """Replaces placeholders with translated text."""
        final_blocks = []
        for block in placeholder_blocks:
            new_block = []
            for line in block:
                # Replace ID__KMV_PH__ with translation
                # Logic: Find match, get ID, lookup translation
                def replacer(match):
                    uid = match.group(1)
                    return translations.get(uid, "") # Default to empty if missing, or maybe keep original placeholder?
                
                new_line = PLACEHOLDER_PATTERN.sub(replacer, line)
                new_block.append(new_line)
            final_blocks.append(new_block)
        return final_blocks

    def write_file(self, blocks: List[List[str]], out_path: Path):
        with open(out_path, "w", encoding="utf-8") as f:
            if self.format_type == 'ass':
                for i, block in enumerate(blocks):
                    f.write("\n".join(block) + "\n")
            else:
                for block in blocks:
                    f.write("\n".join(block) + "\n\n")
