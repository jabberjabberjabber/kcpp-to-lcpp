#!/usr/bin/env python3
"""
Convert KoboldCpp configuration files (.kcpps/.kcppt) to llama.cpp command line flags.
"""

import json
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional


class KoboldToLlamaCppConverter:
    """	Converts KoboldCpp configuration to llama.cpp command line arguments.
    
        Handles mapping between KoboldCpp JSON config parameters and their
        corresponding llama.cpp CLI flags, with warnings for unsupported features.
    """
    
    def __init__(self, target_server=False):
        self.target_server = target_server
        
        # Common mapping from KoboldCpp params to llama.cpp flags
        self.common_mapping = {
            'contextsize': '--ctx-size',
            'threads': '--threads',
            'gpulayers': '--n-gpu-layers',
            'usemmap': '--mmap',  # Special handling needed for boolean inversion
            'usemlock': '--mlock',
            'blasbatchsize': '--batch-size',
            'blasthreads': '--threads-batch',
            'lora': '--lora',
            'promptlimit': '--n-predict',
        }
        
        # Server-specific mappings (only for llama-server)
        self.server_mapping = {
            'port': '--port',
            'host': '--host',
            'password': '--api-key',
            'multiuser': '--parallel',  # Not exact equivalent but related
            'chatcompletionsadapter': '--chat-template',  # Different but related
        }
        
        # Choose appropriate mapping based on target
        if target_server:
            self.param_mapping = {**self.common_mapping, **self.server_mapping}
        else:
            self.param_mapping = self.common_mapping
        
        # Parameters that are KoboldCpp-specific and have no llama.cpp equivalent
        if target_server:
            self.unsupported_params = {
                'flashattention', 'quantkv', 'sdmodel', 'whispermodel',
                'ttsmodel', 'embeddingsmodel', 'websearch', 'remotetunnel',
                'hordemodelname', 'draftmodel', 'enableguidance', 'moeexperts',
                'visionmaxres', 'savedatafile', 'preloadstory'
            }
        else:
            self.unsupported_params = {
                'flashattention', 'quantkv', 'sdmodel', 'whispermodel',
                'ttsmodel', 'embeddingsmodel', 'multiuser', 'websearch', 'remotetunnel',
                'hordemodelname', 'password', 'chatcompletionsadapter', 'visionmaxres',
                'draftmodel', 'enableguidance', 'moeexperts', 'port', 'host',
                'savedatafile', 'preloadstory'
            }
        
        self.warnings = []

    def load_config(self, config_path: str) -> Dict[str, Any]:
        """	Load and parse KoboldCpp configuration file.
        
        Args:
            config_path: Path to .kcpps or .kcppt file
            
        Returns:
            Parsed configuration dictionary
        """
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            return config
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in configuration file: {e}")

    def normalize_path(self, path: str) -> str:
        """	Convert Windows-style paths to Unix-style for better compatibility.
        
        Args:
            path: File path that may use Windows backslashes
            
        Returns:
            Normalized path with forward slashes
        """
        return path.replace('\\', '/')

    def get_model_path(self, config: Dict[str, Any]) -> Optional[str]:
        """	Extract model path from configuration.
        
        Args:
            config: KoboldCpp configuration dictionary
            
        Returns:
            Model file path or URL, None if not found
        """
        # Try model_param first, then model array
        if config.get('model_param'):
            return self.normalize_path(config['model_param'])
        elif config.get('model') and isinstance(config['model'], list) and config['model']:
            return config['model'][0]  # Take first model if multiple
        return None

    def handle_rope_config(self, config: Dict[str, Any]) -> List[str]:
        """	Convert RoPE configuration to llama.cpp format.
        
        Args:
            config: KoboldCpp configuration dictionary
            
        Returns:
            List of rope-related command line arguments
        """
        args = []
        rope_config = config.get('ropeconfig')
        
        if rope_config and isinstance(rope_config, list) and len(rope_config) >= 2:
            freq_scale, freq_base = rope_config[0], rope_config[1]
            
            # Only add if non-default values
            if freq_scale != 0.0:
                args.extend(['--rope-scale', str(freq_scale)])
            if freq_base != 10000.0:
                args.extend(['--rope-freq-base', str(freq_base)])
                
        return args

    def handle_tensor_split(self, config: Dict[str, Any]) -> List[str]:
        """	Convert tensor split configuration to llama.cpp format.
        
        Args:
            config: KoboldCpp configuration dictionary
            
        Returns:
            List of tensor split arguments
        """
        tensor_split = config.get('tensor_split')
        if tensor_split and isinstance(tensor_split, list):
            # Convert list to comma-separated string
            split_str = ','.join(map(str, tensor_split))
            return ['--tensor-split', split_str]
        return []

    def add_warning(self, param: str, reason: str):
        """	Add a warning about unsupported or problematic parameters.
        
        Args:
            param: Parameter name
            reason: Explanation of why it's unsupported
        """
        self.warnings.append(f"Warning: {param} - {reason}")

    def convert_config(self, config: Dict[str, Any]) -> List[str]:
        """	Convert KoboldCpp configuration to llama.cpp command line arguments.
        
        Args:
            config: Parsed KoboldCpp configuration
            
        Returns:
            List of command line arguments for llama.cpp
        """
        args = []
        
        # Handle model path
        model_path = self.get_model_path(config)
        if model_path:
            args.extend(['--model', model_path])
        else:
            self.add_warning('model', 'No model file specified')

        # Handle basic parameter mappings
        for kobold_param, llamacpp_flag in self.param_mapping.items():
            if kobold_param in config and config[kobold_param] is not None:
                value = config[kobold_param]
                
                # Special case handling
                if kobold_param == 'usemmap':
                    # KoboldCpp usemmap=false means we want --no-mmap
                    if not value:
                        args.append('--no-mmap')
                elif kobold_param == 'usemlock':
                    # Only add if explicitly enabled
                    if value:
                        args.append(llamacpp_flag)
                elif kobold_param == 'gpulayers':
                    # Handle -1 (auto) and 0 (disabled)
                    if value != 0:
                        args.extend([llamacpp_flag, str(value)])
                elif kobold_param == 'threads':
                    # Only add if not default (-1)
                    if value > 0:
                        args.extend([llamacpp_flag, str(value)])
                elif kobold_param == 'multiuser':
                    # Map to parallel processing for server
                    if self.target_server and value > 1:
                        args.extend([llamacpp_flag, str(value)])
                elif kobold_param == 'chatcompletionsadapter':
                    # Map chat adapter to chat template if it's a known template
                    if self.target_server and value and value != 'AutoGuess':
                        # Map some common KoboldCpp templates to llama.cpp templates
                        template_mapping = {
                            'gemma-2': 'gemma',
                            'llama-3': 'llama3',
                            'mistral': 'mistral-v1',
                            'chatml': 'chatml'
                        }
                        template = template_mapping.get(value.lower(), value.lower())
                        args.extend([llamacpp_flag, template])
                elif kobold_param == 'password':
                    # Map password to API key for server
                    if self.target_server and value:
                        args.extend([llamacpp_flag, value])
                elif kobold_param == 'host':
                    # Only add host if it's not empty and we're targeting server
                    if self.target_server and value:
                        args.extend([llamacpp_flag, value])
                elif kobold_param == 'port':
                    # Only add port for server and if not default
                    if self.target_server and value != 5001:  # KoboldCpp default
                        args.extend([llamacpp_flag, str(value)])
                elif llamacpp_flag and value:
                    # Generic handling for other parameters
                    if isinstance(value, bool):
                        if value:
                            args.append(llamacpp_flag)
                    else:
                        args.extend([llamacpp_flag, str(value)])

        # Handle special configurations
        args.extend(self.handle_rope_config(config))
        args.extend(self.handle_tensor_split(config))
        
        # Handle LoRA files
        if config.get('lora') and isinstance(config['lora'], list):
            for lora_file in config['lora']:
                if lora_file:
                    args.extend(['--lora', self.normalize_path(lora_file)])

        # Handle multimodal projector
        if config.get('mmproj'):
            args.extend(['--mmproj', self.normalize_path(config['mmproj'])])

        # Check for unsupported features and warn
        for param in self.unsupported_params:
            if config.get(param) and config[param] not in [False, 0, "", None, []]:
                self.add_warning(param, 'not supported in llama.cpp')

        # Special warnings for features that need attention
        if config.get('flashattention'):
            self.add_warning('flashattention', 'not available in standard llama.cpp')
        
        if config.get('quantkv', 0) > 0:
            self.add_warning('quantkv', 'KV cache quantization not available in standard llama.cpp')
            
        # Server-specific warnings
        if not self.target_server:
            if config.get('port') or config.get('host'):
                self.add_warning('server features', 'port/host only available with --target server (use llama-server)')
            if config.get('password'):
                self.add_warning('password', 'authentication only available with --target server (use llama-server)')
            if config.get('multiuser', 1) > 1:
                self.add_warning('multiuser', 'parallel processing only available with --target server (use llama-server)')
        
        # Note about multimodal models requiring mtmd-cli
        if config.get('mmproj') and not self.target_server:
            self.add_warning('mmproj', 'multimodal models may work better with mtmd-cli instead of llama-cli')

        return args

    def format_command_line(self, args: List[str], executable: str = None, 
                           config: Optional[Dict[str, Any]] = None) -> str:
        """	Format arguments into a complete command line.
        
        Args:
            args: List of command line arguments
            executable: Name of the llama.cpp executable (auto-detected if None)
            config: Original config to check for multimodal features
            
        Returns:
            Complete command line string
        """
        # Auto-detect executable if not provided
        if executable is None:
            if self.target_server:
                executable = 'llama-server'
            else:
                executable = 'llama-cli'
        
        # Suggest mtmd-cli for multimodal models when using CLI
        if (not self.target_server and config and config.get('mmproj') and 
            executable == 'llama-cli'):
            self.add_warning('executable', 
                           'Consider using mtmd-cli instead of llama-cli for multimodal models')
        
        return f"{executable} {' '.join(args)}"

    def print_warnings(self):
        """	Print all accumulated warnings to stderr.
        """
        if self.warnings:
            print("\n" + "="*50, file=sys.stderr)
            print("CONVERSION WARNINGS:", file=sys.stderr)
            print("="*50, file=sys.stderr)
            for warning in self.warnings:
                print(warning, file=sys.stderr)
            print("="*50 + "\n", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description='Convert KoboldCpp configuration to llama.cpp command line arguments'
    )
    parser.add_argument('config_file', help='Path to .kcpps or .kcppt configuration file')
    parser.add_argument('--target', '-t', choices=['cli', 'server'], default='server',
                       help='Target llama.cpp tool: cli for llama-cli, server for llama-server (default: server)')
    parser.add_argument('--executable', '-e', default=None, 
                       help='llama.cpp executable name (auto-detected based on target if not specified)')
    parser.add_argument('--args-only', '-a', action='store_true',
                       help='Output only the arguments without executable name')
    parser.add_argument('--no-warnings', '-q', action='store_true',
                       help='Suppress warning messages')
    
    args = parser.parse_args()
    
    try:
        target_server = (args.target == 'server')
        converter = KoboldToLlamaCppConverter(target_server=target_server)
        config = converter.load_config(args.config_file)
        llamacpp_args = converter.convert_config(config)
        
        if args.args_only:
            print(' '.join(llamacpp_args))
        else:
            print(converter.format_command_line(llamacpp_args, args.executable, config))
        
        if not args.no_warnings:
            converter.print_warnings()
            
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
