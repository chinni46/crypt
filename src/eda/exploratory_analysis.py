import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import List, Dict, Optional, Tuple, Union
import logging
from datetime import datetime, timedelta
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class CryptoAnalyzer:
    """
    A class for performing exploratory data analysis (EDA) on cryptocurrency data.
    """
    
    def __init__(self, df: Optional[pd.DataFrame] = None):
        """
        Initialize the CryptoAnalyzer with an optional DataFrame.
        
        Args:
            df: Optional pandas DataFrame with OHLCV data
        """
        self.df = df.copy() if df is not None else None
        self._validate_dataframe()
    
    def _validate_dataframe(self):
        """Validate that the DataFrame has the required OHLCV columns."""
        if self.df is None:
            return
            
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in self.df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
    
    def set_data(self, df: pd.DataFrame):
        """
        Set or update the DataFrame.
        
        Args:
            df: pandas DataFrame with OHLCV data
        """
        self.df = df.copy()
        self._validate_dataframe()
    
    def summary_statistics(self) -> pd.DataFrame:
        """
        Generate summary statistics for the DataFrame.
        
        Returns:
            DataFrame with summary statistics
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        return self.df.describe()
    
    def plot_price_series(self, figsize: Tuple[int, int] = (14, 7), 
                         title: str = 'Price Series', 
                         log_scale: bool = False) -> plt.Figure:
        """
        Plot the price series (open, high, low, close).
        
        Args:
            figsize: Figure size (width, height)
            title: Plot title
            log_scale: Whether to use log scale for y-axis
            
        Returns:
            Matplotlib Figure object
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot candlestick-like bars
        ax.fill_between(self.df.index, 
                       self.df['low'], 
                       self.df['high'], 
                       color='grey', 
                       alpha=0.4,
                       label='Range (Low-High)')
        
        # Plot close price line
        ax.plot(self.df.index, 
               self.df['close'], 
               color='blue', 
               linewidth=1.5, 
               label='Close Price')
        
        # Customize the plot
        ax.set_title(title, fontsize=16)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend()
        
        # Set log scale if requested
        if log_scale:
            ax.set_yscale('log')
            ax.set_ylabel('Price (log scale)', fontsize=12)
        
        plt.tight_layout()
        return fig
    
    def plot_volume(self, figsize: Tuple[int, int] = (14, 5), 
                   title: str = 'Trading Volume') -> plt.Figure:
        """
        Plot the trading volume.
        
        Args:
            figsize: Figure size (width, height)
            title: Plot title
            
        Returns:
            Matplotlib Figure object
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot volume as bars
        ax.bar(self.df.index, 
              self.df['volume'], 
              color='blue', 
              alpha=0.7, 
              label='Volume')
        
        # Calculate and plot moving average of volume
        if len(self.df) >= 20:  # Only if we have enough data
            volume_ma = self.df['volume'].rolling(window=20).mean()
            ax.plot(self.df.index, 
                   volume_ma, 
                   color='red', 
                   linewidth=1.5, 
                   label='20-period MA')
        
        # Customize the plot
        ax.set_title(title, fontsize=16)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Volume', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend()
        
        plt.tight_layout()
        return fig
    
    def plot_returns_distribution(self, period: int = 1, 
                                figsize: Tuple[int, int] = (14, 5),
                                bins: int = 100) -> plt.Figure:
        """
        Plot the distribution of returns.
        
        Args:
            period: Period for calculating returns (e.g., 1 for daily, 5 for weekly)
            figsize: Figure size (width, height)
            bins: Number of bins for the histogram
            
        Returns:
            Matplotlib Figure object
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        # Calculate returns
        returns = self.df['close'].pct_change(periods=period).dropna()
        
        # Create figure and axis
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot histogram
        sns.histplot(returns, 
                    bins=bins, 
                    kde=True, 
                    ax=ax1,
                    color='blue',
                    alpha=0.6)
        
        # Add vertical lines for mean and median
        mean_return = returns.mean()
        median_return = returns.median()
        
        ax1.axvline(mean_return, 
                   color='red', 
                   linestyle='--', 
                   linewidth=1.5, 
                   label=f'Mean: {mean_return:.4f}')
        
        ax1.axvline(median_return, 
                   color='green', 
                   linestyle='--', 
                   linewidth=1.5, 
                   label=f'Median: {median_return:.4f}')
        
        # Add title and labels
        period_str = 'Daily' if period == 1 else f'{period}-Period'
        ax1.set_title(f'{period_str} Returns Distribution', fontsize=14)
        ax1.set_xlabel('Returns')
        ax1.set_ylabel('Frequency')
        ax1.legend()
        
        # Plot Q-Q plot
        stats.probplot(returns, dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot of Returns', fontsize=14)
        
        plt.tight_layout()
        return fig
    
    def plot_rolling_statistics(self, window: int = 20, 
                              figsize: Tuple[int, int] = (14, 10)) -> plt.Figure:
        """
        Plot rolling statistics (mean and standard deviation) of returns.
        
        Args:
            window: Rolling window size
            figsize: Figure size (width, height)
            
        Returns:
            Matplotlib Figure object
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        # Calculate daily returns
        returns = self.df['close'].pct_change().dropna()
        
        # Calculate rolling statistics
        rolling_mean = returns.rolling(window=window).mean()
        rolling_std = returns.rolling(window=window).std()
        
        # Create figure and axis
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
        
        # Plot rolling mean
        ax1.plot(returns.index, 
                rolling_mean, 
                color='blue', 
                label=f'Rolling Mean ({window}-day)')
        
        ax1.axhline(returns.mean(), 
                   color='red', 
                   linestyle='--', 
                   label='Overall Mean')
        
        ax1.set_title(f'Rolling Mean of Returns ({window}-day window)', fontsize=14)
        ax1.set_ylabel('Returns')
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.6)
        
        # Plot rolling standard deviation
        ax2.plot(returns.index, 
                rolling_std, 
                color='green', 
                label=f'Rolling Std Dev ({window}-day)')
        
        ax2.axhline(returns.std(), 
                   color='red', 
                   linestyle='--', 
                   label='Overall Std Dev')
        
        ax2.set_title(f'Rolling Volatility of Returns ({window}-day window)', fontsize=14)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Volatility')
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        return fig
    
    def plot_correlation_heatmap(self, columns: List[str] = None,
                               figsize: Tuple[int, int] = (12, 10),
                               annot: bool = True,
                               cmap: str = 'coolwarm') -> plt.Figure:
        """
        Plot a correlation heatmap of selected columns.
        
        Args:
            columns: List of columns to include in the correlation matrix.
                     If None, uses all numeric columns.
            figsize: Figure size (width, height)
            annot: Whether to annotate the heatmap with correlation values
            cmap: Color map to use for the heatmap
            
        Returns:
            Matplotlib Figure object
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        # Select numeric columns if not specified
        if columns is None:
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        else:
            numeric_cols = [col for col in columns if col in self.df.columns]
        
        # Calculate correlation matrix
        corr = self.df[numeric_cols].corr()
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        # Create figure and axis
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot heatmap
        sns.heatmap(corr, 
                   mask=mask, 
                   annot=annot, 
                   cmap=cmap, 
                   vmin=-1, 
                   vmax=1, 
                   center=0,
                   square=True, 
                   linewidths=.5, 
                   cbar_kws={"shrink": .8},
                   ax=ax)
        
        # Customize the plot
        ax.set_title('Correlation Heatmap', fontsize=16)
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        return fig
    
    def plot_seasonal_decomposition(self, period: int = None,
                                  model: str = 'additive',
                                  figsize: Tuple[int, int] = (14, 10)) -> plt.Figure:
        """
        Perform and plot seasonal decomposition of the time series.
        
        Args:
            period: Period of the seasonality. If None, will be inferred.
            model: Type of decomposition ('additive' or 'multiplicative')
            figsize: Figure size (width, height)
            
        Returns:
            Matplotlib Figure object
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        # If period is not specified, try to infer it
        if period is None:
            # For daily data, common periods are 7 (weekly) and 30 (monthly)
            if len(self.df) > 30:
                period = 7  # Default to weekly seasonality
            else:
                period = 5  # For shorter series
        
        # Perform seasonal decomposition
        result = seasonal_decompose(
            self.df['close'], 
            model=model, 
            period=period, 
            extrapolate_trend='freq'
        )
        
        # Create figure and axis
        fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=figsize)
        
        # Plot observed
        result.observed.plot(ax=ax1, color='blue')
        ax1.set_ylabel('Observed')
        
        # Plot trend
        result.trend.plot(ax=ax2, color='green')
        ax2.set_ylabel('Trend')
        
        # Plot seasonal
        result.seasonal.plot(ax=ax3, color='red')
        ax3.set_ylabel('Seasonal')
        
        # Plot residual
        result.resid.plot(ax=ax4, color='purple')
        ax4.set_ylabel('Residual')
        
        # Add title
        fig.suptitle(f'Seasonal Decomposition ({model.capitalize()})', fontsize=16)
        
        plt.tight_layout()
        return fig
    
    def plot_autocorrelation(self, lags: int = 40,
                           figsize: Tuple[int, int] = (14, 8)) -> plt.Figure:
        """
        Plot autocorrelation and partial autocorrelation functions.
        
        Args:
            lags: Number of lags to display
            figsize: Figure size (width, height)
            
        Returns:
            Matplotlib Figure object
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        # Calculate returns if not already present
        if 'return' not in self.df.columns:
            returns = self.df['close'].pct_change().dropna()
        else:
            returns = self.df['return'].dropna()
        
        # Create figure and axis
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
        
        # Plot ACF
        plot_acf(returns, lags=lags, ax=ax1, alpha=0.05)
        ax1.set_title('Autocorrelation Function (ACF)', fontsize=14)
        
        # Plot PACF
        plot_pacf(returns, lags=lags, ax=ax2, alpha=0.05, method='ols')
        ax2.set_title('Partial Autocorrelation Function (PACF)', fontsize=14)
        
        plt.tight_layout()
        return fig
    
    def plot_drawdown(self, figsize: Tuple[int, int] = (14, 7)) -> plt.Figure:
        """
        Plot the drawdown of the price series.
        
        Args:
            figsize: Figure size (width, height)
            
        Returns:
            Matplotlib Figure object
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        # Calculate cumulative returns
        returns = self.df['close'].pct_change()
        cumulative = (1 + returns).cumprod()
        
        # Calculate running maximum
        running_max = np.maximum.accumulate(cumulative)
        running_max[running_max < 1] = 1
        
        # Calculate drawdown
        drawdown = (cumulative) / running_max - 1
        
        # Create figure and axis
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, gridspec_kw={'height_ratios': [2, 1]})
        
        # Plot cumulative returns
        ax1.plot(cumulative.index, cumulative, label='Cumulative Returns', color='blue')
        ax1.plot(running_max.index, running_max, label='Peak', color='red', linestyle='--')
        ax1.set_title('Cumulative Returns and Drawdown', fontsize=16)
        ax1.set_ylabel('Cumulative Returns')
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.6)
        
        # Plot drawdown
        ax2.fill_between(drawdown.index, drawdown * 100, 0, 
                        where=drawdown < 0, 
                        facecolor='red', 
                        alpha=0.3,
                        label='Drawdown')
        
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Drawdown (%)')
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        return fig
    
    def plot_volatility_clustering(self, window: int = 20,
                                 figsize: Tuple[int, int] = (14, 10)) -> plt.Figure:
        """
        Plot volatility clustering in returns.
        
        Args:
            window: Window size for calculating rolling volatility
            figsize: Figure size (width, height)
            
        Returns:
            Matplotlib Figure object
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        # Calculate returns
        returns = self.df['close'].pct_change().dropna()
        
        # Calculate rolling volatility (standard deviation)
        rolling_vol = returns.rolling(window=window).std() * np.sqrt(252)  # Annualized
        
        # Create figure and axis
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
        
        # Plot returns
        ax1.plot(returns.index, returns, color='blue', alpha=0.7)
        ax1.set_title('Daily Returns', fontsize=14)
        ax1.set_ylabel('Returns')
        ax1.grid(True, linestyle='--', alpha=0.6)
        
        # Plot rolling volatility
        ax2.plot(rolling_vol.index, rolling_vol, color='red', alpha=0.7)
        ax2.set_title(f'Rolling Volatility ({window}-day window, Annualized)', fontsize=14)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Volatility')
        ax2.grid(True, linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        return fig
    
    def plot_interactive_candlestick(self, title: str = 'Candlestick Chart',
                                   show_volume: bool = True) -> go.Figure:
        """
        Create an interactive candlestick chart with volume using Plotly.
        
        Args:
            title: Chart title
            show_volume: Whether to show volume as a subplot
            
        Returns:
            Plotly Figure object
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        # Create subplots if volume is enabled
        if show_volume:
            fig = make_subplots(
                rows=2, 
                cols=1, 
                shared_xaxes=True, 
                vertical_spacing=0.03,
                row_heights=[0.7, 0.3],
                subplot_titles=(title, 'Volume')
            )
        else:
            fig = go.Figure()
        
        # Add candlestick trace
        candlestick = go.Candlestick(
            x=self.df.index,
            open=self.df['open'],
            high=self.df['high'],
            low=self.df['low'],
            close=self.df['close'],
            name='Price',
            increasing_line_color='green',
            decreasing_line_color='red'
        )
        
        if show_volume:
            # Add candlestick to first subplot
            fig.add_trace(candlestick, row=1, col=1)
            
            # Add volume bars to second subplot
            colors = ['green' if close >= open_ else 'red' 
                     for close, open_ in zip(self.df['close'], self.df['open'])]
            
            volume_bars = go.Bar(
                x=self.df.index,
                y=self.df['volume'],
                name='Volume',
                marker_color=colors,
                opacity=0.7
            )
            
            fig.add_trace(volume_bars, row=2, col=1)
            
            # Update layout for subplots
            fig.update_layout(
                title_text=title,
                height=800,
                showlegend=False,
                xaxis2_rangeslider_visible=False
            )
            
            # Update y-axes
            fig.update_yaxes(title_text='Price', row=1, col=1)
            fig.update_yaxes(title_text='Volume', row=2, col=1)
            
        else:
            # Add only candlestick to the figure
            fig.add_trace(candlestick)
            
            # Update layout for single plot
            fig.update_layout(
                title=title,
                yaxis_title='Price',
                xaxis_rangeslider_visible=True,
                height=600
            )
        
        # Update x-axis
        fig.update_xaxes(
            rangeslider_visible=False,
            rangeselector=dict(
                buttons=list([
                    dict(count=1, label='1m', step='month', stepmode='backward'),
                    dict(count=6, label='6m', step='month', stepmode='backward'),
                    dict(count=1, label='YTD', step='year', stepmode='todate'),
                    dict(count=1, label='1y', step='year', stepmode='backward'),
                    dict(step='all')
                ])
            )
        )
        
        return fig
    
    def generate_report(self, output_file: str = 'crypto_analysis_report.html'):
        """
        Generate an HTML report with various visualizations and statistics.
        
        Args:
            output_file: Path to save the HTML report
        """
        if self.df is None:
            raise ValueError("No data available. Call set_data() first.")
        
        try:
            import plotly.io as pio
            from datetime import datetime
            
            # Create a list to store all figures
            figures = []
            
            # 1. Add title and timestamp
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            title = f"<h1>Cryptocurrency Analysis Report</h1>"
            title += f"<p>Generated on: {timestamp}</p>"
            title += f"<p>Date Range: {self.df.index[0].strftime('%Y-%m-%d')} to {self.df.index[-1].strftime('%Y-%m-%d')}</p>"
            title += f"<p>Number of Data Points: {len(self.df):,}</p>"
            
            # 2. Add summary statistics
            stats_section = "<h2>Summary Statistics</h2>"
            stats_df = self.summary_statistics()
            stats_section += stats_df.to_html(classes='table table-striped')
            
            # 3. Generate visualizations
            # Candlestick chart
            candlestick_fig = self.plot_interactive_candlestick()
            
            # Returns distribution
            returns_fig = self.plot_returns_distribution()
            
            # Drawdown
            drawdown_fig = self.plot_drawdown()
            
            # Volatility clustering
            vol_fig = self.plot_volatility_clustering()
            
            # Seasonal decomposition
            try:
                seasonal_fig = self.plot_seasonal_decomposition()
            except Exception as e:
                logger.warning(f"Could not generate seasonal decomposition: {str(e)}")
                seasonal_fig = None
            
            # ACF/PACF
            acf_fig = self.plot_autocorrelation()
            
            # Correlation heatmap
            corr_fig = self.plot_correlation_heatmap()
            
            # Save all figures to HTML
            with open(output_file, 'w') as f:
                # Write HTML header
                f.write("""
                <!DOCTYPE html>
                <html>
                <head>
                    <title>Cryptocurrency Analysis Report</title>
                    <style>
                        body { font-family: Arial, sans-serif; margin: 20px; }
                        .figure { margin: 30px 0; }
                        h1 { color: #2c3e50; }
                        h2 { color: #3498db; margin-top: 40px; border-bottom: 1px solid #eee; padding-bottom: 10px; }
                        .table { border-collapse: collapse; width: 100%; margin: 20px 0; }
                        .table th, .table td { border: 1px solid #ddd; padding: 8px; text-align: left; }
                        .table th { background-color: #f2f2f2; }
                        .table tr:nth-child(even) { background-color: #f9f9f9; }
                    </style>
                </head>
                <body>
                """)
                
                # Add title and stats
                f.write(title)
                f.write(stats_section)
                
                # Add candlestick chart
                f.write("<h2>Price and Volume</h2>")
                f.write(pio.to_html(candlestick_fig, full_html=False, include_plotlyjs='cdn'))
                
                # Add returns distribution
                f.write("<h2>Returns Analysis</h2>")
                f.write("<div class='figure'>")
                f.write("<h3>Returns Distribution</h3>")
                f.write(pio.to_html(returns_fig, full_html=False, include_plotlyjs='cdn'))
                f.write("</div>")
                
                # Add drawdown
                f.write("<div class='figure'>")
                f.write("<h3>Drawdown Analysis</h3>")
                f.write(pio.to_html(drawdown_fig, full_html=False, include_plotlyjs='cdn'))
                f.write("</div>")
                
                # Add volatility clustering
                f.write("<h2>Volatility Analysis</h2>")
                f.write("<div class='figure'>")
                f.write(pio.to_html(vol_fig, full_html=False, include_plotlyjs='cdn'))
                f.write("</div>")
                
                # Add seasonal decomposition if available
                if seasonal_fig is not None:
                    f.write("<h2>Seasonal Decomposition</h2>")
                    f.write("<div class='figure'>")
                    f.write(pio.to_html(seasonal_fig, full_html=False, include_plotlyjs='cdn'))
                    f.write("</div>")
                
                # Add ACF/PACF
                f.write("<h2>Autocorrelation Analysis</h2>")
                f.write("<div class='figure'>")
                f.write(pio.to_html(acf_fig, full_html=False, include_plotlyjs='cdn'))
                f.write("</div>")
                
                # Add correlation heatmap
                f.write("<h2>Feature Correlation</h2>")
                f.write("<div class='figure'>")
                f.write(pio.to_html(corr_fig, full_html=False, include_plotlyjs='cdn'))
                f.write("</div>")
                
                # Close HTML
                f.write("""
                </body>
                </html>
                """)
            
            logger.info(f"Report generated successfully: {output_file}")
            
        except ImportError:
            logger.error("Plotly is required to generate HTML reports. Install with: pip install plotly")
        except Exception as e:
            logger.error(f"Error generating report: {str(e)}")
            raise
