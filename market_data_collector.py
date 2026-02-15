import logging
from typing import Dict, Any
import aiohttp
from datetime import datetime, timedelta
from tenacity import retry, stop_after_attempt, wait_exponential

class MarketDataCollector:
    """
    Class responsible for collecting real-time and historical market data from various sources.
    
    Attributes:
        api_keys: Dictionary containing API keys for different data providers.
        data_sources: List of tuples specifying data source URLs and parameters.
        session: aiohttp client session for making HTTP requests.
    """

    def __init__(self, config: Dict[str, Any]):
        self.api_keys = config.get('api_keys', {})
        self.data_sources = config.get('data_sources', [])
        self.session = aiohttp.ClientSession()
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def fetch_data(self, source: str) -> Dict:
        """
        Fetches market data from a specified source with retry logic.
        
        Args:
            source: Name of the data source to fetch from.
            
        Returns:
            Dictionary containing the fetched data.
            
        Raises:
            Exception: If fetching fails after multiple attempts.
        """
        try:
            url, params = self.data_sources[source]
            async with self.session.get(url, params=params) as response:
                if response.status != 200:
                    raise ValueError(f"Failed to fetch data from {source}. Status code: {response.status}")
                
                data = await response.json()
                return data
        except Exception as e:
            self.logger.error(f"Error fetching data from {source}: {str(e)}")
            raise

    async def get_real_time_data(self) -> Dict:
        """
        Fetches real-time market data from all configured sources.
        
        Returns:
            Dictionary mapping source names to their fetched data.
        """
        results = {}
        for source in self.data_sources:
            try:
                data = await self.fetch_data(source)
                results[source] = data
            except Exception as e:
                self.logger.warning(f"Failed to fetch data from {source}. Skipping.")
                
        return results

    async def get_historical_data(self, start_date: str) -> Dict:
        """
        Fetches historical market data up to the specified start date.
        
        Args:
            start_date: Start date in 'YYYY-MM-DD' format.
            
        Returns:
            Dictionary containing historical data for each source.
        """
        end_date = datetime.today().strftime('%Y-%m-%d')
        results = {}
        
        for source in self.data_sources:
            try:
                params = {'start': start_date, 'end': end_date}
                data = await self.fetch_data(source, params)
                results[source] = data
            except Exception as e:
                self.logger.warning(f"Failed to fetch historical data from {source}. Skipping.")
                
        return results

    def __del__(self):
        """
        Closes the aiohttp session when the object is destroyed.
        """
        try:
            self.session.close()
        except Exception as e:
            self.logger.error(f"Error closing aiohttp session: {str(e)}")