import { defineConfig } from '@playwright/test';
export default defineConfig({testDir:'./tests',testMatch:'*.spec.ts',workers:1,timeout:180000,use:{baseURL:process.env.GAME_TEST_URL||'http://127.0.0.1:3000',headless:true,channel:'chromium',screenshot:'only-on-failure'},reporter:'list'});
