"""
XGBoost-based Antivirus Model with 2-Layer Architecture
========================================================
Layer 1 (Static): Analyzes PE file structure (size, entropy, sections, imports)
Layer 2 (Advanced): Analyzes behavioral indicators (suspicious APIs, network, obfuscation)

Features (20 total):
  Static (1-11): file_size, byte_entropy, byte_histogram_mean, max_section_entropy,
                 text_section_entropy, entry_point_section_entropy, number_of_sections,
                 section_size_std, number_of_imported_dlls, number_of_imported_functions,
                 import_function_ratio
  Advanced (12-20): uses_VirtualAlloc, uses_CreateRemoteThread, uses_WriteProcessMemory,
                    uses_GetProcAddress, url_count, ip_address_count,
                    powershell_or_cmd_string_flag, wx_section_count,
                    suspicious_section_name_flag
"""

__version__ = "1.0.0"

STATIC_FEATURES = [
    "file_size",
    "byte_entropy",
    "byte_histogram_mean",
    "max_section_entropy",
    "text_section_entropy",
    "entry_point_section_entropy",
    "number_of_sections",
    "section_size_std",
    "number_of_imported_dlls",
    "number_of_imported_functions",
    "import_function_ratio",
]

ADVANCED_FEATURES = [
    "uses_VirtualAlloc",
    "uses_CreateRemoteThread",
    "uses_WriteProcessMemory",
    "uses_GetProcAddress",
    "url_count",
    "ip_address_count",
    "powershell_or_cmd_string_flag",
    "wx_section_count",
    "suspicious_section_name_flag",
]

ALL_FEATURES = STATIC_FEATURES + ADVANCED_FEATURES
