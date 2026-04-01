"""
PE File Feature Extractor
=========================
Extracts all 20 features from PE (Portable Executable) files using pefile library.
Supports both individual file extraction and batch processing of directories.
"""

import math
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pefile

# Suspicious section names commonly used by packers/obfuscators
SUSPICIOUS_SECTION_NAMES = {
    b"UPX", b"UPX0", b"UPX1", b"UPX2",
    b"ASPack", b".aspack",
    b"MPRESS", b".MPRESS1", b".MPRESS2",
    b".themida", b".vmp0", b".vmp1", b".vmp2",
    b".petite", b".yP", b".adata",
    b"PEC2", b"pec1", b"pec2",
    b".nsp0", b".nsp1", b".nsp2",
}

# Suspicious API functions for behavioral detection
SUSPICIOUS_APIS = {
    "VirtualAlloc": "uses_VirtualAlloc",
    "CreateRemoteThread": "uses_CreateRemoteThread",
    "WriteProcessMemory": "uses_WriteProcessMemory",
    "GetProcAddress": "uses_GetProcAddress",
}

# Regex patterns for network indicators
URL_PATTERN = re.compile(
    rb"https?://[a-zA-Z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+"
)
IP_PATTERN = re.compile(
    rb"\b(?:\d{1,3}\.){3}\d{1,3}\b"
)

# PowerShell/CMD related strings
POWERSHELL_CMD_STRINGS = [
    b"powershell", b"PowerShell", b"POWERSHELL",
    b"cmd.exe", b"CMD.EXE", b"cmd /c", b"cmd /k",
    b"Invoke-Expression", b"IEX", b"Invoke-WebRequest",
    b"Start-Process", b"New-Object",
    b"System.Net.WebClient", b"DownloadString",
    b"DownloadFile", b"EncodedCommand",
]


def _calculate_entropy(data: bytes) -> float:
    """Calculate Shannon entropy of a byte sequence."""
    if not data:
        return 0.0
    byte_counts = Counter(data)
    length = len(data)
    entropy = 0.0
    for count in byte_counts.values():
        if count > 0:
            probability = count / length
            entropy -= probability * math.log2(probability)
    return entropy


def _calculate_byte_histogram_mean(data: bytes) -> float:
    """Calculate the mean of the byte histogram (frequency distribution)."""
    if not data:
        return 0.0
    byte_counts = Counter(data)
    frequencies = [byte_counts.get(i, 0) for i in range(256)]
    return float(np.mean(frequencies))


def _get_section_name_clean(section: pefile.SectionStructure) -> bytes:
    """Get cleaned section name (strip null bytes)."""
    return section.Name.rstrip(b"\x00")


def extract_features_from_pe(file_path: str) -> Optional[Dict[str, float]]:
    """
    Extract all 20 features from a single PE file.

    Args:
        file_path: Path to the PE file (exe/dll)

    Returns:
        Dictionary with all 20 features, or None if extraction fails
    """
    try:
        pe = pefile.PE(file_path, fast_load=False)
    except (pefile.PEFormatError, Exception):
        return None

    features: Dict[str, float] = {}

    # Read raw file bytes for entropy and string analysis
    try:
        with open(file_path, "rb") as f:
            raw_data = f.read()
    except (IOError, OSError):
        return None

    # ===== STATIC FEATURES (1-11) =====

    # 1. file_size
    features["file_size"] = float(os.path.getsize(file_path))

    # 2. byte_entropy (Shannon entropy of entire file)
    features["byte_entropy"] = _calculate_entropy(raw_data)

    # 3. byte_histogram_mean
    features["byte_histogram_mean"] = _calculate_byte_histogram_mean(raw_data)

    # 4. max_section_entropy
    section_entropies = []
    for section in pe.sections:
        section_data = section.get_data()
        section_entropies.append(_calculate_entropy(section_data))
    features["max_section_entropy"] = max(section_entropies) if section_entropies else 0.0

    # 5. text_section_entropy
    text_entropy = 0.0
    for section in pe.sections:
        name = _get_section_name_clean(section)
        if name in (b".text", b".TEXT", b"CODE"):
            text_entropy = _calculate_entropy(section.get_data())
            break
    features["text_section_entropy"] = text_entropy

    # 6. entry_point_section_entropy
    entry_point_entropy = 0.0
    try:
        ep_offset = pe.OPTIONAL_HEADER.AddressOfEntryPoint
        for section in pe.sections:
            if (section.VirtualAddress
                    <= ep_offset
                    < section.VirtualAddress + section.Misc_VirtualSize):
                entry_point_entropy = _calculate_entropy(section.get_data())
                break
    except (AttributeError, Exception):
        pass
    features["entry_point_section_entropy"] = entry_point_entropy

    # 7. number_of_sections
    features["number_of_sections"] = float(len(pe.sections))

    # 8. section_size_std (standard deviation of section raw sizes)
    section_sizes = [float(s.SizeOfRawData) for s in pe.sections]
    features["section_size_std"] = float(np.std(section_sizes)) if section_sizes else 0.0

    # 9. number_of_imported_dlls
    num_dlls = 0
    num_functions = 0
    if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
        num_dlls = len(pe.DIRECTORY_ENTRY_IMPORT)
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            num_functions += len(entry.imports)
    features["number_of_imported_dlls"] = float(num_dlls)

    # 10. number_of_imported_functions
    features["number_of_imported_functions"] = float(num_functions)

    # 11. import_function_ratio (functions per DLL)
    features["import_function_ratio"] = (
        float(num_functions) / float(num_dlls) if num_dlls > 0 else 0.0
    )

    # ===== ADVANCED FEATURES (12-20) =====

    # 12-15. Suspicious API usage flags
    imported_functions_set: set = set()
    if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            for imp in entry.imports:
                if imp.name:
                    imported_functions_set.add(imp.name.decode("utf-8", errors="ignore"))

    for api_name, feature_name in SUSPICIOUS_APIS.items():
        features[feature_name] = 1.0 if api_name in imported_functions_set else 0.0

    # 16. url_count
    urls_found = URL_PATTERN.findall(raw_data)
    features["url_count"] = float(len(urls_found))

    # 17. ip_address_count
    ips_found = IP_PATTERN.findall(raw_data)
    # Filter out common false positives (version strings like 1.0.0.0)
    valid_ips = []
    for ip in ips_found:
        parts = ip.split(b".")
        if all(0 <= int(p) <= 255 for p in parts):
            # Skip likely version strings (0.0.0.0, 1.0.0.0, etc.)
            if ip not in (b"0.0.0.0", b"1.0.0.0", b"1.0.0.1"):
                valid_ips.append(ip)
    features["ip_address_count"] = float(len(valid_ips))

    # 18. powershell_or_cmd_string_flag
    has_ps_cmd = 0.0
    for pattern in POWERSHELL_CMD_STRINGS:
        if pattern in raw_data:
            has_ps_cmd = 1.0
            break
    features["powershell_or_cmd_string_flag"] = has_ps_cmd

    # 19. wx_section_count (sections with both Write + Execute permissions)
    wx_count = 0
    for section in pe.sections:
        characteristics = section.Characteristics
        is_writable = bool(characteristics & pefile.SECTION_CHARACTERISTICS["IMAGE_SCN_MEM_WRITE"])
        is_executable = bool(characteristics & pefile.SECTION_CHARACTERISTICS["IMAGE_SCN_MEM_EXECUTE"])
        if is_writable and is_executable:
            wx_count += 1
    features["wx_section_count"] = float(wx_count)

    # 20. suspicious_section_name_flag
    has_suspicious_section = 0.0
    for section in pe.sections:
        name = _get_section_name_clean(section)
        if name in SUSPICIOUS_SECTION_NAMES:
            has_suspicious_section = 1.0
            break
    features["suspicious_section_name_flag"] = has_suspicious_section

    pe.close()
    return features


def extract_features_from_directory(
    directory: str,
    label: int,
    extensions: Tuple[str, ...] = (".exe", ".dll"),
) -> List[Dict[str, float]]:
    """
    Extract features from all PE files in a directory.

    Args:
        directory: Path to directory containing PE files
        label: Label to assign (1 = malware, 0 = clean/benign)
        extensions: File extensions to process

    Returns:
        List of feature dictionaries with 'label' field added
    """
    results = []
    if not os.path.isdir(directory):
        print(f"[WARNING] Directory not found: {directory}")
        return results

    files = [
        f for f in os.listdir(directory)
        if any(f.lower().endswith(ext) for ext in extensions)
    ]

    print(f"[INFO] Processing {len(files)} files from {directory} (label={label})...")

    for i, filename in enumerate(files):
        filepath = os.path.join(directory, filename)
        features = extract_features_from_pe(filepath)
        if features is not None:
            features["label"] = float(label)
            features["filename"] = filename
            results.append(features)

        if (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{len(files)} files...")

    print(f"[INFO] Successfully extracted features from {len(results)}/{len(files)} files")
    return results
