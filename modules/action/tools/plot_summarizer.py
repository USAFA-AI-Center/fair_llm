import json
import logging
import pandas as pd
from typing import Dict, List, Any
from core.interfaces.tools import AbstractTool
from core.interfaces.llm import AbstractChatModel

logger = logging.getLogger(__name__)

class PlotSummarizer(AbstractTool):
    """
    Tool for analyzing plots and data to generate summaries.
    Can work with or without actually loading the image file.
    """
    
    name = "plot_summarizer"
    description = (
        "Analyzes plot metadata and underlying data to generate "
        "comprehensive summaries for users."
    )
    
    def __init__(self, llm: AbstractChatModel):
        self.llm = llm
    
    def use(self, tool_input: str) -> str:
        """
        Generate a summary based on plot metadata and data.
        
        Args:
            tool_input: JSON containing plot metadata and data analysis
            
        Returns:
            Human-readable summary of the visualization
        """
        try:
            input_data = json.loads(tool_input)
            
            # Extract relevant information
            plot_metadata = input_data.get('plot_metadata', {})
            data_analysis = input_data.get('data_analysis', {})
            original_data = input_data.get('original_data', {})
            
            # Generate summary using LLM
            summary = self._generate_summary_with_llm(
                plot_metadata, 
                data_analysis,
                original_data
            )
            
            return json.dumps({
                'status': 'success',
                'summary': summary,
                'key_insights': self._extract_key_insights(data_analysis, original_data)
            }, indent=2)
            
        except Exception as e:
            logger.error(f"PlotSummarizer error: {e}")
            return json.dumps({
                'status': 'error',
                'error': str(e)
            }, indent=2)
    
    def _generate_summary_with_llm(self, plot_metadata: Dict[str, Any],
                                   data_analysis: Dict[str, Any],
                                   original_data: Dict[str, Any]) -> str:
        """Use LLM to generate a comprehensive summary"""
        
        from fairlib import Message
        
        prompt = f"""
Generate a concise, informative summary of a data visualization based on the following information:

Plot Details:
- Type: {plot_metadata.get('plot_type', 'Unknown')}
- Title: {plot_metadata.get('title', 'Data Visualization')}
- Data dimensions: {plot_metadata.get('data_shape', {})}
- File saved at: {plot_metadata.get('file_name', 'output plot')}

Data Analysis:
{json.dumps(data_analysis, indent=2)}

Original Data Sample:
- Columns: {original_data.get('columns', [])}
- First few rows: {original_data.get('rows', [])[:5]}

Please provide:
1. A brief description of what the plot shows
2. Key trends or patterns visible in the data
3. Any notable insights or anomalies
4. The overall story the data tells

Keep the summary under 150 words and make it accessible to a general audience.
"""
        
        response = self.llm.chat([Message(role="system", content=prompt)])
        
        return response.strip()
    
    def _extract_key_insights(self, data_analysis: Dict[str, Any], 
                             original_data: Dict[str, Any]) -> List[str]:
        """Extract key statistical insights from the data"""
        insights = []
        
        # Time series insights
        if data_analysis.get('has_time_series'):
            insights.append("This is time series data showing changes over time")
        
        # Data size insights
        num_rows = data_analysis.get('num_rows', 0)
        if num_rows > 1000:
            insights.append(f"Large dataset with {num_rows:,} data points")
        elif num_rows < 10:
            insights.append(f"Small dataset with only {num_rows} data points")
        
        # Column insights
        num_numeric = len(data_analysis.get('numeric_columns', []))
        if num_numeric > 3:
            insights.append(f"Multi-dimensional data with {num_numeric} numeric variables")
        
        # Add statistical insights if we have numeric data
        if original_data.get('rows') and data_analysis.get('numeric_columns'):
            df = pd.DataFrame(
                original_data['rows'], 
                columns=original_data['columns']
            )
            
            for col in data_analysis['numeric_columns'][:2]:  # First 2 numeric columns
                try:
                    values = pd.to_numeric(df[col], errors='coerce').dropna()
                    if len(values) > 0:
                        insights.append(
                            f"{col}: ranges from {values.min():.2f} to {values.max():.2f}"
                        )
                except:
                    pass
        
        return insights[:5]  # Limit to 5 insights