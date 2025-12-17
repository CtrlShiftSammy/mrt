import asyncio
from telegram import Bot

BOT_TOKEN = '7535905628:AAH3X2_8X1tUlSvqfvSc-KUj9kEqNdMh_mw'
TARGET_CHAT_ID = 5642006266

async def notify_user(text: str) -> None:
    bot = Bot(token=BOT_TOKEN)
    await bot.send_message(chat_id=TARGET_CHAT_ID, text=text)

# Example usage when a condition in your code is met:
if __name__ == "__main__":
    # Replace this with your actual condition
    condition_met = True  
    if condition_met:
        asyncio.run(notify_user("Your condition was met!"))