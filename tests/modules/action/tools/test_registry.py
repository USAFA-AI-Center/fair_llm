"""
Unit tests for the ToolRegistry class.

This module tests the concrete implementation of AbstractToolRegistry,
ensuring proper tool registration, retrieval, and error handling.
"""

import unittest
from unittest.mock import Mock, patch
from typing import Dict

# Import the modules to test
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../')))

from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry


class MockTool(AbstractTool):
    """A mock tool for testing purposes."""
    
    def __init__(self, name: str, description: str = "A test tool"):
        self.name = name
        self.description = description
    
    def use(self, tool_input: str) -> str:
        """Mock implementation of the use method."""
        return f"Mock tool {self.name} processed: {tool_input}"


class MockToolWithoutDescription(AbstractTool):
    """A mock tool without description for testing purposes."""
    
    def __init__(self, name: str):
        self.name = name
    
    def use(self, tool_input: str) -> str:
        """Mock implementation of the use method."""
        return f"Mock tool {self.name} processed: {tool_input}"


class TestToolRegistry(unittest.TestCase):
    """Test cases for the ToolRegistry class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.registry = ToolRegistry()
        self.mock_tool1 = MockTool("calculator", "A calculator tool")
        self.mock_tool2 = MockTool("file_reader", "A file reading tool")
        self.mock_tool3 = MockTool("data_processor", "A data processing tool")
    
    def test_init(self):
        """Test that ToolRegistry initializes correctly."""
        registry = ToolRegistry()
        self.assertIsInstance(registry, AbstractToolRegistry)
        self.assertEqual(registry._tools, {})
    
    def test_register_tool_success(self):
        """Test successful tool registration."""
        with patch('fairlib.modules.action.tools.registry.logger') as mock_logger:
            self.registry.register_tool(self.mock_tool1)
            
            # Check that tool was added to registry
            self.assertIn("calculator", self.registry._tools)
            self.assertEqual(self.registry._tools["calculator"], self.mock_tool1)
            
            # Check that logger was called with correct message
            mock_logger.info.assert_called_with("Registered tool: calculator")
    
    def test_register_tool_without_name(self):
        """Test that registering a tool without a name raises ValueError."""
        tool_without_name = MockTool("", "Tool without name")
        tool_without_name.name = ""
        
        with self.assertRaises(ValueError) as context:
            self.registry.register_tool(tool_without_name)
        
        self.assertEqual(str(context.exception), "Tool must have a non-empty name attribute.")
    
    def test_register_tool_with_none_name(self):
        """Test that registering a tool with None name raises ValueError."""
        tool_with_none_name = MockTool("calculator", "Tool with None name")
        tool_with_none_name.name = None
        
        with self.assertRaises(ValueError) as context:
            self.registry.register_tool(tool_with_none_name)
        
        self.assertEqual(str(context.exception), "Tool must have a non-empty name attribute.")
    
    def test_register_tool_without_name_attribute(self):
        """Test that registering a tool without a name attribute raises ValueError."""
        tool_without_name_attr = MockTool("calculator", "Tool without name attribute")
        delattr(tool_without_name_attr, 'name')
        
        with self.assertRaises(ValueError) as context:
            self.registry.register_tool(tool_without_name_attr)
        
        self.assertEqual(str(context.exception), "Tool must have a 'name' attribute.")
    
    def test_register_invalid_tool_type(self):
        """Test that registering an invalid tool type raises ValueError."""
        invalid_tool = "not a tool"
        
        with self.assertRaises(ValueError) as context:
            self.registry.register_tool(invalid_tool)
        
        self.assertIn("Tool must have a 'name' attribute", str(context.exception))
    
    def test_register_tool_overwrite(self):
        """Test that registering a tool with the same name overwrites the previous one."""
        with patch('fairlib.modules.action.tools.registry.logger') as mock_logger:
            self.registry.register_tool(self.mock_tool1)
            
            # Create a new tool with the same name
            new_calculator = MockTool("calculator", "A new calculator tool")
            self.registry.register_tool(new_calculator)
        
        # Check that the new tool replaced the old one
        self.assertEqual(self.registry._tools["calculator"], new_calculator)
        self.assertNotEqual(self.registry._tools["calculator"], self.mock_tool1)
        
        # Check that warning was logged
        mock_logger.warning.assert_called_with("Tool 'calculator' already exists in registry. Overwriting.")
    
    def test_register_tools(self):
        """Test registering multiple tools at once."""
        with patch('fairlib.modules.action.tools.registry.logger') as mock_logger:
            tools = [self.mock_tool1, self.mock_tool2, self.mock_tool3]
            self.registry.register_tools(tools)
        
        expected_tools = {
            "calculator": self.mock_tool1,
            "file_reader": self.mock_tool2,
            "data_processor": self.mock_tool3
        }
        
        self.assertEqual(self.registry._tools, expected_tools)
        mock_logger.info.assert_called_with("Registered 3 tools")
    
    def test_get_tool_existing(self):
        """Test retrieving an existing tool."""
        with patch('fairlib.modules.action.tools.registry.logger') as mock_logger:
            self.registry.register_tool(self.mock_tool1)
            
            retrieved_tool = self.registry.get_tool("calculator")
            self.assertEqual(retrieved_tool, self.mock_tool1)
            mock_logger.debug.assert_called_with("Retrieved tool: calculator")
    
    def test_get_tool_nonexistent(self):
        """Test retrieving a non-existent tool returns None."""
        with patch('fairlib.modules.action.tools.registry.logger') as mock_logger:
            retrieved_tool = self.registry.get_tool("nonexistent_tool")
            self.assertIsNone(retrieved_tool)
            mock_logger.debug.assert_called_with("Tool not found: nonexistent_tool")
    
    def test_get_tool_empty_name(self):
        """Test that getting a tool with empty name returns None."""
        with patch('fairlib.modules.action.tools.registry.logger') as mock_logger:
            retrieved_tool = self.registry.get_tool("")
            self.assertIsNone(retrieved_tool)
            mock_logger.warning.assert_called_with("Attempted to get tool with empty name")
    
    def test_get_all_tools_empty(self):
        """Test getting all tools when registry is empty."""
        all_tools = self.registry.get_all_tools()
        self.assertEqual(all_tools, {})
    
    def test_get_all_tools_with_tools(self):
        """Test getting all tools when registry has tools."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
            self.registry.register_tool(self.mock_tool2)
        
        all_tools = self.registry.get_all_tools()
        expected_tools = {
            "calculator": self.mock_tool1,
            "file_reader": self.mock_tool2
        }
        self.assertEqual(all_tools, expected_tools)
    
    def test_get_all_tools_returns_copy(self):
        """Test that get_all_tools returns a copy, not the original dictionary."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
        
        all_tools = self.registry.get_all_tools()
        
        # Modify the returned dictionary
        all_tools["new_tool"] = MockTool("new_tool")
        
        # Check that the original registry is not affected
        self.assertNotIn("new_tool", self.registry._tools)
        self.assertEqual(len(self.registry._tools), 1)
    
    def test_get_tool_names(self):
        """Test getting all tool names."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
            self.registry.register_tool(self.mock_tool2)
        
        tool_names = self.registry.get_tool_names()
        expected_names = ["calculator", "file_reader"]
        self.assertEqual(set(tool_names), set(expected_names))
    
    def test_has_tool(self):
        """Test checking if a tool exists."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
        
        self.assertTrue(self.registry.has_tool("calculator"))
        self.assertFalse(self.registry.has_tool("nonexistent"))
    
    def test_remove_tool_existing(self):
        """Test removing an existing tool."""
        with patch('fairlib.modules.action.tools.registry.logger') as mock_logger:
            self.registry.register_tool(self.mock_tool1)
            
            result = self.registry.remove_tool("calculator")
        
        self.assertTrue(result)
        self.assertNotIn("calculator", self.registry._tools)
        mock_logger.info.assert_called_with("Removed tool: calculator")
    
    def test_remove_tool_nonexistent(self):
        """Test removing a non-existent tool."""
        with patch('fairlib.modules.action.tools.registry.logger') as mock_logger:
            result = self.registry.remove_tool("nonexistent")
        
        self.assertFalse(result)
        mock_logger.warning.assert_called_with("Attempted to remove non-existent tool: nonexistent")
    
    def test_clear(self):
        """Test clearing all tools from registry."""
        with patch('fairlib.modules.action.tools.registry.logger') as mock_logger:
            self.registry.register_tool(self.mock_tool1)
            self.registry.register_tool(self.mock_tool2)
            
            self.registry.clear()
        
        self.assertEqual(len(self.registry._tools), 0)
        mock_logger.info.assert_called_with("Cleared all tools from registry")
    
    def test_count(self):
        """Test counting tools in registry."""
        self.assertEqual(self.registry.count(), 0)
        
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
            self.assertEqual(self.registry.count(), 1)
            
            self.registry.register_tool(self.mock_tool2)
            self.assertEqual(self.registry.count(), 2)
    
    def test_is_empty(self):
        """Test checking if registry is empty."""
        self.assertTrue(self.registry.is_empty())
        
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
            self.assertFalse(self.registry.is_empty())
    
    def test_get_tools_by_type(self):
        """Test getting tools by type."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
            self.registry.register_tool(self.mock_tool2)
        
        # Get all MockTool instances
        mock_tools = self.registry.get_tools_by_type(MockTool)
        self.assertEqual(len(mock_tools), 2)
        self.assertIn(self.mock_tool1, mock_tools)
        self.assertIn(self.mock_tool2, mock_tools)
        
        # Get tools by a different type (should return empty)
        other_tools = self.registry.get_tools_by_type(str)
        self.assertEqual(len(other_tools), 0)
    
    def test_get_tool_descriptions(self):
        """Test getting tool descriptions."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
            self.registry.register_tool(self.mock_tool2)
        
        descriptions = self.registry.get_tool_descriptions()
        expected_descriptions = {
            "calculator": "A calculator tool",
            "file_reader": "A file reading tool"
        }
        self.assertEqual(descriptions, expected_descriptions)
    
    def test_magic_methods(self):
        """Test magic methods (__len__, __contains__, __iter__, __repr__)."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
            self.registry.register_tool(self.mock_tool2)
        
        # Test __len__
        self.assertEqual(len(self.registry), 2)
        
        # Test __contains__
        self.assertIn("calculator", self.registry)
        self.assertNotIn("nonexistent", self.registry)
        
        # Test __iter__
        tool_names = list(self.registry)
        self.assertEqual(set(tool_names), {"calculator", "file_reader"})
        
        # Test __repr__
        repr_str = repr(self.registry)
        self.assertIn("ToolRegistry", repr_str)
        self.assertIn("calculator", repr_str)
        self.assertIn("file_reader", repr_str)
        self.assertIn("2 tools", repr_str)
    
    def test_tool_registry_integration(self):
        """Test the complete workflow of registering and using tools."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            # Register tools
            self.registry.register_tool(self.mock_tool1)
            self.registry.register_tool(self.mock_tool2)
            
            # Get all tools
            all_tools = self.registry.get_all_tools()
            self.assertEqual(len(all_tools), 2)
            
            # Get individual tools
            calculator = self.registry.get_tool("calculator")
            file_reader = self.registry.get_tool("file_reader")
            
            # Test that tools work correctly
            self.assertEqual(calculator.use("2+2"), "Mock tool calculator processed: 2+2")
            self.assertEqual(file_reader.use("test.txt"), "Mock tool file_reader processed: test.txt")
    
    def test_tool_with_special_characters_in_name(self):
        """Test registering tools with special characters in names."""
        special_tool = MockTool("tool-with-dashes", "Tool with dashes")
        underscore_tool = MockTool("tool_with_underscores", "Tool with underscores")
        number_tool = MockTool("tool123", "Tool with numbers")
        
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(special_tool)
            self.registry.register_tool(underscore_tool)
            self.registry.register_tool(number_tool)
        
        self.assertIn("tool-with-dashes", self.registry._tools)
        self.assertIn("tool_with_underscores", self.registry._tools)
        self.assertIn("tool123", self.registry._tools)
    
    def test_unicode_tool_names(self):
        """Test registering tools with unicode names."""
        unicode_tool = MockTool("cálculadora", "Unicode calculator")
        
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(unicode_tool)
        
        self.assertIn("cálculadora", self.registry._tools)
        retrieved_tool = self.registry.get_tool("cálculadora")
        self.assertEqual(retrieved_tool, unicode_tool)


class TestToolRegistryEdgeCases(unittest.TestCase):
    """Test edge cases and boundary conditions for ToolRegistry."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.registry = ToolRegistry()
        self.mock_tool1 = MockTool("calculator", "A calculator tool")
        self.mock_tool2 = MockTool("file_reader", "A file reading tool")
    
    def test_register_tool_with_very_long_name(self):
        """Test registering a tool with a very long name."""
        long_name = "a" * 1000
        long_name_tool = MockTool(long_name, "Tool with very long name")
        
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(long_name_tool)
        
        self.assertIn(long_name, self.registry._tools)
        retrieved_tool = self.registry.get_tool(long_name)
        self.assertEqual(retrieved_tool, long_name_tool)
    
    def test_register_many_tools(self):
        """Test registering many tools to ensure no performance issues."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            for i in range(1000):
                tool = MockTool(f"tool_{i}", f"Tool number {i}")
                self.registry.register_tool(tool)
        
        self.assertEqual(len(self.registry._tools), 1000)
        
        # Test retrieval of tools
        for i in range(1000):
            tool = self.registry.get_tool(f"tool_{i}")
            self.assertIsNotNone(tool)
            self.assertEqual(tool.name, f"tool_{i}")
    
    def test_concurrent_access_simulation(self):
        """Test that the registry handles rapid successive operations correctly."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            # Rapidly register and retrieve tools
            for i in range(100):
                tool = MockTool(f"tool_{i}", f"Tool {i}")
                self.registry.register_tool(tool)
                retrieved = self.registry.get_tool(f"tool_{i}")
                self.assertEqual(retrieved, tool)
        
        # Verify all tools are present
        all_tools = self.registry.get_all_tools()
        self.assertEqual(len(all_tools), 100)
    
    def test_remove_and_readd_tool(self):
        """Test removing a tool and then adding it back."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
            self.assertTrue(self.registry.has_tool("calculator"))
            
            self.registry.remove_tool("calculator")
            self.assertFalse(self.registry.has_tool("calculator"))
            
            self.registry.register_tool(self.mock_tool1)
            self.assertTrue(self.registry.has_tool("calculator"))
    
    def test_clear_and_add_tools(self):
        """Test clearing registry and then adding tools back."""
        with patch('fairlib.modules.action.tools.registry.logger'):
            self.registry.register_tool(self.mock_tool1)
            self.registry.register_tool(self.mock_tool2)
            self.assertEqual(self.registry.count(), 2)
            
            self.registry.clear()
            self.assertEqual(self.registry.count(), 0)
            self.assertTrue(self.registry.is_empty())
            
            self.registry.register_tool(self.mock_tool1)
            self.assertEqual(self.registry.count(), 1)
            self.assertFalse(self.registry.is_empty())


if __name__ == '__main__':
    unittest.main()
